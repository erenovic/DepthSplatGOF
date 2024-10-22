from dataclasses import dataclass, replace
import time
import colorsys
import numpy as np
from viser import CameraHandle, GuiNumberHandle, ViserServer, CameraFrustumHandle, SceneNodeHandle, Gui3dContainerHandle, Icon, GuiEvent
import viser.transforms as vtf
from typing import Optional
import splines

from src.visualization.visergui.panels.transform_panel import ModelPose

@dataclass
class Keyframe:
    position: np.ndarray
    wxyz: np.ndarray
    override_fov_enabled: bool
    override_fov_value: float
    aspect: float
    enable_model_transform: bool
    model_sizes: list[float]
    model_poses: list[ModelPose]

    @staticmethod
    def from_camera(
            camera: CameraHandle,
            enable_model_transform: bool,
            model_size_sliders: list[GuiNumberHandle],
            model_poses: list[ModelPose],
            aspect: float,
    ) -> "Keyframe":
        model_sizes = [i.value for i in model_size_sliders]
        model_poses_copied = [i.copy() for i in model_poses]
        return Keyframe(
            camera.position,
            camera.wxyz,
            override_fov_enabled=False,
            override_fov_value=camera.fov,
            aspect=aspect,
            enable_model_transform=enable_model_transform,
            model_sizes=model_sizes,
            model_poses=model_poses_copied,
        )

    def update_model_poses(self, model_size_sliders: list[GuiNumberHandle], model_poses: list[ModelPose]) -> None:
        if model_size_sliders is None:
            model_size_sliders = []
        if model_poses is None:
            model_poses = []

        model_sizes = [i.value for i in model_size_sliders]
        model_poses_copied = [i.copy() for i in model_poses]
        self.model_sizes = model_sizes
        self.model_poses = model_poses_copied

class CameraPath:
    def __init__(self, server: ViserServer, viewer):
        self._server = server
        self._viewer = viewer
        self._keyframes: dict[int, tuple[Keyframe, CameraFrustumHandle]] = {}
        self._keyframe_counter: int = 0
        self._spline: Optional[SceneNodeHandle] = None
        self._camera_edit_panel: Optional[Gui3dContainerHandle] = None

        self._orientation_spline: Optional[splines.KochanekBartels] = None
        self._model_orientation_splines: Optional[list[splines.KochanekBartels]] = None
        self._position_spline: Optional[splines.KochanekBartels] = None
        self._model_position_splines: Optional[list[splines.KochanekBartels]] = None
        self._model_size_splines: Optional[list[splines.KochanekBartels]] = None
        self._fov_spline: Optional[splines.KochanekBartels] = None
        self._keyframes_visible: bool = True

        # These parameters should be overridden externally.
        self.loop: bool = False
        self.smoothness: float = 0.5  # Tension / alpha term.
        self.default_fov: float = 0.0

    def set_keyframes_visible(self, visible: bool) -> None:
        self._keyframes_visible = visible
        for keyframe in self._keyframes.values():
            keyframe[1].visible = visible

    def set_splines_visible(self, visible: bool) -> None:
        self._splines_visible = visible
        self._spline.visible = visible

    def add_camera(self, keyframe: Keyframe, keyframe_index: Optional[int] = None) -> None:
        """Add a new camera, or replace an old one if `keyframe_index` is passed in."""
        server = self._server

        # Add a keyframe if we aren't replacing an existing one.
        if keyframe_index is None:
            keyframe_index = self._keyframe_counter
            self._keyframe_counter += 1

        frustum_handle = server.scene.add_camera_frustum(
            f"/render_cameras/{keyframe_index}",
            fov=keyframe.override_fov_value if keyframe.override_fov_enabled else self.default_fov,
            aspect=keyframe.aspect,
            scale=0.1,
            color=(127, 127, 127),
            wxyz=keyframe.wxyz,
            position=keyframe.position,
            visible=self._keyframes_visible,
        )

        @frustum_handle.on_click
        def _(_) -> None:
            with server.add_3d_gui_container(
                    "/camera_edit_panel",
                    wxyz=keyframe.wxyz,
                    position=keyframe.position,
            ) as camera_edit_panel:
                self._camera_edit_panel = camera_edit_panel
                override_fov = server.gui.add_checkbox("Override FOV", initial_value=keyframe.override_fov_enabled)
                override_fov_degrees = server.gui.add_slider(
                    "Override FOV (degrees)",
                    5.0,
                    175.0,
                    step=0.1,
                    initial_value=keyframe.override_fov_value * 180.0 / np.pi,
                    disabled=not keyframe.override_fov_enabled,
                )
                enable_model_transform = server.gui.add_checkbox("Enable Model Transform", initial_value=keyframe.enable_model_transform)
                delete_button = server.gui.add_button("Delete", color="red", icon=Icon.TRASH)
                go_to_button = server.gui.add_button("Go to")
                update_model_poses = server.gui.add_button("Use Current Model Poses")
                close_button = server.gui.add_button("Close")

                @override_fov.on_update
                def _(_) -> None:
                    keyframe.override_fov_enabled = override_fov.value
                    override_fov_degrees.disabled = not override_fov.value
                    self.add_camera(keyframe, keyframe_index)

                @override_fov_degrees.on_update
                def _(_) -> None:
                    keyframe.override_fov_value = override_fov_degrees.value / 180.0 * np.pi
                    self.add_camera(keyframe, keyframe_index)

                @enable_model_transform.on_update
                def _(_) -> None:
                    keyframe.enable_model_transform = enable_model_transform.value
                    self.update_spline()

                @update_model_poses.on_click
                def _(event: GuiEvent) -> None:
                    with event.client.gui.add_modal("Confirm") as modal:
                        event.client.gui.add_markdown("Update model poses to current?")
                        confirm_button = event.client.gui.add_button("Yes", color="red")
                        cancel_button = event.client.gui.add_button("Cancel")

                        @confirm_button.on_click
                        def _(_) -> None:
                            keyframe.update_model_poses(self._viewer.transform_panel.model_size_sliders, self._viewer.transform_panel.model_poses)
                            self.update_spline()
                            modal.close()

                        @cancel_button.on_click
                        def _(_) -> None:
                            modal.close()

                @delete_button.on_click
                def _(event: GuiEvent) -> None:
                    assert event.client is not None
                    with event.client.gui.add_modal("Confirm") as modal:
                        event.client.gui.add_markdown("Delete keyframe?")
                        confirm_button = event.client.gui.add_button("Yes", color="red", icon=Icon.TRASH)
                        exit_button = event.client.gui.add_button("Cancel")

                        @confirm_button.on_click
                        def _(_) -> None:
                            assert camera_edit_panel is not None

                            keyframe_id = None
                            for i, keyframe_tuple in self._keyframes.items():
                                if keyframe_tuple[1] is frustum_handle:
                                    keyframe_id = i
                                    break
                            assert keyframe_id is not None

                            self._keyframes.pop(keyframe_id)
                            frustum_handle.remove()
                            camera_edit_panel.remove()
                            modal.close()
                            self.update_spline()

                        @exit_button.on_click
                        def _(_) -> None:
                            modal.close()

                @go_to_button.on_click
                def _(event: GuiEvent) -> None:
                    assert event.client is not None
                    client = event.client
                    T_world_current = vtf.SE3.from_rotation_and_translation(
                        vtf.SO3(client.camera.wxyz), client.camera.position
                    )
                    T_world_target = vtf.SE3.from_rotation_and_translation(
                        vtf.SO3(keyframe.wxyz), keyframe.position
                    ) @ vtf.SE3.from_translation(np.array([0.0, 0.0, -0.5]))

                    T_current_target = T_world_current.inverse() @ T_world_target

                    for j in range(10):
                        T_world_set = T_world_current @ vtf.SE3.exp(T_current_target.log() * j / 9.0)

                        # Important bit: we atomically set both the orientation and the position
                        # of the camera.
                        with client.atomic():
                            client.camera.wxyz = T_world_set.rotation().wxyz
                            client.camera.position = T_world_set.translation()

                            if keyframe.enable_model_transform:
                                for model_idx in range(len(keyframe.model_sizes)):
                                    self._viewer.gaussian_model.transform_with_vectors(
                                        model_idx,
                                        scale=keyframe.model_sizes[model_idx],
                                        r_wxyz=keyframe.model_poses[model_idx].wxyz,
                                        t_xyz=keyframe.model_poses[model_idx].position,
                                    )
                                    self._viewer.transform_panel.set_model_transform_control_value(
                                        model_idx,
                                        wxyz=keyframe.model_poses[model_idx].wxyz,
                                        position=keyframe.model_poses[model_idx].position,
                                    )

                        time.sleep(1.0 / 30.0)

                @close_button.on_click
                def _(_) -> None:
                    assert camera_edit_panel is not None
                    camera_edit_panel.remove()

        self._keyframes[keyframe_index] = (keyframe, frustum_handle)

    def update_aspect(self, aspect: float) -> None:
        for keyframe_index, frame in self._keyframes.items():
            frame = replace(frame[0], aspect=aspect)
            self.add_camera(frame, keyframe_index=keyframe_index)

    def reset(self) -> None:
        for frame in self._keyframes.values():
            frame[1].remove()
        self._keyframes.clear()
        self.update_spline()

    def interpolate_pose_and_fov(self, normalized_t: float) -> Optional[tuple[vtf.SE3, float, list, list]]:
        if len(self._keyframes) < 2:
            return None
        # TODO: this doesn't need to be constantly re-instantiated.
        self._fov_spline = splines.KochanekBartels(
            [
                keyframe[0].override_fov_value if keyframe[0].override_fov_enabled else self.default_fov
                for keyframe in self._keyframes.values()
            ],
            tcb=(self.smoothness, 0.0, 0.0),
            endconditions="closed" if self.loop else "natural",
        )

        assert self._orientation_spline is not None
        assert self._position_spline is not None
        assert self._fov_spline is not None
        max_t = len(self._keyframes) if self.loop else len(self._keyframes) - 1
        t = max_t * normalized_t
        quat = self._orientation_spline.evaluate(t)
        assert isinstance(quat, splines.quaternion.UnitQuaternion)

        model_pose_max_t = 0
        for i in self._keyframes:
            keyframe = self._keyframes[i][0]
            if keyframe.enable_model_transform:
                model_pose_max_t += 1
        model_pose_max_t -= 1  # not self.loop
        model_pose_t = model_pose_max_t * normalized_t

        # model pose
        model_sizes = []
        model_poses = []
        for i in range(len(self._model_position_splines)):
            model_sizes.append(self._model_size_splines[i].evaluate(model_pose_t))
            model_quat = self._model_orientation_splines[i].evaluate(model_pose_t)
            model_poses.append({
                "wxyz": np.array([model_quat.scalar, *model_quat.vector]),
                "position": self._model_position_splines[i].evaluate(model_pose_t),
            })

        return (
            vtf.SE3.from_rotation_and_translation(
                vtf.SO3(np.array([quat.scalar, *quat.vector])),
                self._position_spline.evaluate(t),
            ),
            float(self._fov_spline.evaluate(t)),
            model_sizes,
            model_poses,
        )

    def update_spline(self) -> None:
        keyframes = list(self._keyframes.values())
        if len(keyframes) <= 1:
            if self._spline is not None:
                self._spline.remove()
                self._spline = None
            return

        # Update internal splines.
        self._orientation_spline = splines.KochanekBartels(
            [
                splines.quaternion.UnitQuaternion.from_unit_xyzw(np.roll(keyframe[0].wxyz, shift=-1))
                for keyframe in keyframes
            ],
            tcb=(self.smoothness, 0.0, 0.0),
            endconditions="closed" if self.loop else "natural",
        )
        self._position_spline = splines.KochanekBartels(
            [keyframe[0].position for keyframe in keyframes],
            tcb=(self.smoothness, 0.0, 0.0),
            endconditions="closed" if self.loop else "natural",
        )
        # Update model internal splines
        model_count = len(keyframes[0][0].model_sizes)
        self._model_orientation_splines = []
        self._model_position_splines = []
        self._model_size_splines = []
        for model_idx in range(model_count):
            # collect model pose from all frames
            model_size_list = []
            model_pose_list: list[np.ndarray | None] = []
            for keyframe in keyframes:
                if keyframe[0].enable_model_transform is False:
                    continue
                model_size_list.append(keyframe[0].model_sizes[model_idx])
                model_pose_list.append(keyframe[0].model_poses[model_idx])

            # skip if frames < 2
            if len(model_size_list) < 2:
                break

            self._model_orientation_splines.append(splines.quaternion.KochanekBartels(
                [
                    splines.quaternion.UnitQuaternion.from_unit_xyzw(np.roll(model_pose.wxyz, shift=-1))
                    for model_pose in model_pose_list
                ],
                tcb=(self.smoothness, 0.0, 0.0),
                # endconditions="closed" if self.loop else "natural",
            ))
            self._model_position_splines.append(splines.KochanekBartels(
                [model_pose.position for model_pose in model_pose_list],
                tcb=(self.smoothness, 0.0, 0.0),
                # endconditions="closed" if self.loop else "natural",
            ))
            self._model_size_splines.append(splines.KochanekBartels(
                model_size_list,
                tcb=(self.smoothness, 0.0, 0.0),
                # endconditions="closed" if self.loop else "natural",
            ))

        # Update visualized spline.
        num_keyframes = len(keyframes) + 1 if self.loop else len(keyframes)
        points_array = np.array(
            [self._position_spline.evaluate(t) for t in np.linspace(0, num_keyframes - 1, num_keyframes * 100)]
        )
        colors_array = np.array([colorsys.hls_to_rgb(h, 0.5, 1.0) for h in np.linspace(0.0, 1.0, len(points_array))])
        self._spline = self._server.scene.add_point_cloud(
            "/render_camera_spline",
            points=points_array,
            colors=colors_array,
            point_size=0.035,
        )