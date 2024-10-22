import time
import threading
import json
from datetime import datetime
from typing import TYPE_CHECKING, Optional
import viser
from viser import ViserServer
from pathlib import Path
import numpy as np
import viser.transforms as vtf

from src.visualization.visergui.panels.render_panel_helpers import CameraPath, Keyframe

if TYPE_CHECKING:
    from src.visualization.visergui.gui import ViserViewer


class RenderPanel:
    def __init__(
        self,
        server: ViserServer, 
        viewer: "ViserViewer", 
        background_color: tuple[float, float, float],
        sh_degree: int
    ):
        self.server = server 
        self.viewer = viewer 
        self.play_preview = False 
        self.json_data = None
        self.preview_cameras = None
        self.populate_render_tab(
            self.server,
            self.viewer,
            Path("./renders/"),
            background_color,
            sh_degree,
        )

    def populate_render_tab(
        self,
        server: ViserServer,
        viewer: "ViserViewer",
        datapath: Path,
        background_color: tuple[float, float, float],
        sh_degree: int,
    ) -> None:
        
        with server.gui.add_folder("Camera Options"):
            fov_degrees = server.gui.add_slider(
                "FOV",
                initial_value=90,
                min=1,
                max=175,
                step=1,
                hint="Field-of-view for rendering, which can also be overridden on a per-keyframe basis.",
            )

            @fov_degrees.on_update
            def _(_) -> None:
                fov_radians = fov_degrees.value * np.pi / 180.0
                for client in server.get_clients().values():
                    client.camera.fov = fov_radians
                camera_path.default_fov = fov_radians

                # Updating the aspect ratio will also re-render the camera frustums.
                # Could rethink this.
                camera_path.update_aspect(resolution.value[0] / resolution.value[1])

            resolution = server.gui.add_vector2(
                "Resolution",
                initial_value=(1920, 1080),
                min=(50, 50),
                max=(10_000, 10_000),
                step=1,
                hint="Render output resolution in pixels.",
            )

            @resolution.on_update
            def _(_) -> None:
                """Update the aspect ratio for all cameras when the resolution changes."""
                camera_path.update_aspect(resolution.value[0] / resolution.value[1])

            camera_type = server.gui.add_dropdown(
                "Camera Type",
                ("Perspective", "Fisheye", "Equirectangular"),
                initial_value="Perspective",
                hint="Camera model to render with.",
                visible=False,
            )

            add_button = server.gui.add_button(
                "Add keyframe",
                icon=viser.Icon.PLUS,
                hint="Add a new keyframe at the current pose.",
            )

            def add_camera(event: viser.GuiEvent, enable_model_transform: bool):
                assert event.client_id is not None
                camera = server.get_clients()[event.client_id].camera

                # Add this camera to the path.
                camera_path.add_camera(
                    Keyframe.from_camera(
                        camera,
                        enable_model_transform=enable_model_transform,
                        model_size_sliders=viewer.transform_panel.model_size_sliders if viewer.transform_panel is not None else [],
                        model_poses=viewer.transform_panel.model_poses if viewer.transform_panel is not None else [],
                        aspect=resolution.value[0] / resolution.value[1],
                    ),
                )
                camera_path.update_spline()

            @add_button.on_click
            def _(event: viser.GuiEvent) -> None:
                add_camera(event, enable_model_transform=True)

            if viewer.transform_panel is not None:
                add_without_model_transform_button = server.gui.add_button(
                    "Add keyframe w/o model transform",
                    icon=viser.Icon.PLUS,
                    hint="Add a new keyframe at the current pose, but without model transform.",
                    visible = False,
                )

                @add_without_model_transform_button.on_click
                def _(event: viser.GuiEvent) -> None:
                    add_camera(event, enable_model_transform=False)

            clear_keyframes_button = server.gui.add_button(
                "Clear keyframes",
                icon=viser.Icon.TRASH,
                hint="Remove all keyframes from the render path.",
            )

            @clear_keyframes_button.on_click
            def _(event: viser.GuiEvent) -> None:
                assert event.client_id is not None

                client = server.get_clients()[event.client_id]

                with client.gui.add_modal("Confirm") as modal:
                    client.gui.add_markdown("Clear all keyframes?")
                    confirm_button = client.gui.add_button("Yes", color="red", icon=viser.Icon.TRASH)
                    exit_button = client.gui.add_button("Cancel")

                    @confirm_button.on_click
                    def _(_) -> None:
                        camera_path.reset()
                        modal.close()

                        # Clear move handles.
                        if len(transform_controls) > 0:
                            for t in transform_controls:
                                t.remove()
                            transform_controls.clear()
                            return

                    @exit_button.on_click
                    def _(_) -> None:
                        modal.close()

        with server.gui.add_folder("Path Options"):
            smoothness = server.gui.add_slider(
                "Spline Tension",
                min=0.0,
                max=1.0,
                initial_value=0.0,
                step=0.01,
                hint="Tension parameter for adjusting smoothness of spline interpolation.",
            )
            @smoothness.on_update
            def _(_) -> None:
                camera_path.smoothness = smoothness.value
                camera_path.update_spline()

            loop = server.gui.add_checkbox("Loop", False)
            @loop.on_update
            def _(_) -> None:
                camera_path.loop = loop.value
                camera_path.update_spline()

            self.move_checkbox = server.gui.add_checkbox(
                "frame control",
                initial_value=False,
                hint="Toggle move handles for keyframes in the scene.",
            )

            @self.move_checkbox.on_update
            def _(event: viser.GuiEvent) -> None:
                # Clear move handles when toggled off.
                if self.move_checkbox.value is False:
                    for t in transform_controls:
                        t.remove()
                    transform_controls.clear()
                    return

                def _make_transform_controls_callback(
                        keyframe: tuple[Keyframe, viser.SceneNodeHandle],
                        controls: viser.TransformControlsHandle,
                ) -> None:
                    @controls.on_update
                    def _(_) -> None:
                        keyframe[0].wxyz = controls.wxyz
                        keyframe[0].position = controls.position

                        keyframe[1].wxyz = controls.wxyz
                        keyframe[1].position = controls.position

                        camera_path.update_spline()

                # Show move handles.
                assert event.client is not None
                for keyframe_index, keyframe in camera_path._keyframes.items():
                    controls = event.client.add_transform_controls(
                        f"/keyframe_move/{keyframe_index}",
                        scale=0.4,
                        wxyz=keyframe[0].wxyz,
                        position=keyframe[0].position,
                    )
                    transform_controls.append(controls)
                    _make_transform_controls_callback(keyframe, controls)

        playback_folder = server.gui.add_folder("Playback")
        with playback_folder:
            self.duration_number = server.gui.add_number("Duration (sec)", min=0.0, max=1e8, step=0.1, initial_value=4.0)
            self.framerate_number = server.gui.add_number("Frame rate (FPS)", min=0.1, max=240.0, step=1, initial_value=30.0)
            framerate_buttons = server.gui.add_button_group("", ("24", "30", "60"))

            @framerate_buttons.on_click
            def _(_) -> None:
                self.framerate_number.value = float(framerate_buttons.value)

            play_button = server.gui.add_button("Trajectory play", icon=viser.Icon.PLAYER_PLAY)
            pause_button = server.gui.add_button("Pause", icon=viser.Icon.PLAYER_PAUSE, visible=False)
            attach_viewport_checkbox = server.gui.add_checkbox("Attach viewport", initial_value=False, visible=False)
            apply_transform_checkbox = server.gui.add_checkbox("Apply Transform", initial_value=False, visible=False)
            self.show_checkbox = server.gui.add_checkbox(
                "Show frames",
                initial_value=True,
                hint="Show keyframes in the scene.",
            )
            self.show_splines = server.gui.add_checkbox(
                "Show paths",
                initial_value=True,
                hint="Show path spline in the scene.",
            )

        @self.show_checkbox.on_update
        def _(_: viser.GuiEvent) -> None:
            camera_path.set_keyframes_visible(self.show_checkbox.value)
        @self.show_splines.on_update
        def _(_: viser.GuiEvent) -> None:
            camera_path.set_splines_visible(self.show_splines.value)

        def add_preview_frame_slider() -> Optional[viser.GuiInputHandle[int]]:
            """
            Helper for creating the current frame # slider. This is removed and
            re-added anytime the `max` value changes.
            """
            max_frame_index = int(self.framerate_number.value * self.duration_number.value) - 1

            if max_frame_index <= 0:
                return None
            with playback_folder:
                self.preview_frame_slider = server.gui.add_slider(
                    "Preview frame",
                    min=0,
                    max=max_frame_index,
                    step=1,
                    initial_value=0,
                    # Place right after the pause button.
                    order=pause_button.order + 0.01,
                )

            @self.preview_frame_slider.on_update
            def _(_) -> None:
                max_frame_index = int(self.framerate_number.value * self.duration_number.value) - 1
                if self.preview_button.visible:
                    maybe_pose_and_fov = camera_path.interpolate_pose_and_fov(
                        self.preview_frame_slider.value / max_frame_index if max_frame_index > 0 else 0
                    )
                    if maybe_pose_and_fov is None:
                        return
                    pose, fov, model_sizes, model_poses = maybe_pose_and_fov
                    server.scene.add_camera_frustum(
                        "/preview_camera",
                        fov=fov,
                        aspect=resolution.value[0] / resolution.value[1],
                        scale=0.35,
                        wxyz=pose.rotation().wxyz,
                        position=pose.translation(),
                        color=(10, 200, 30),
                        # Hack: hide green frustum if the viewport is attached.
                        # This is a waste of bandwidth, but will ensure that any old
                        # frustums are removed/aren't rendered.
                        #
                        # Easy to fix with a global variable.
                        visible=not attach_viewport_checkbox.value,
                    )

                    def apply_transform():
                        for model_idx in range(len(model_sizes)):
                            viewer.gaussian_model.transform_with_vectors(
                                model_idx,
                                scale=model_sizes[model_idx],
                                r_wxyz=model_poses[model_idx]["wxyz"],
                                t_xyz=model_poses[model_idx]["position"],
                            )
                            viewer.transform_panel.set_model_transform_control_value(model_idx, model_poses[model_idx]["wxyz"], model_poses[model_idx]["position"])

                    if attach_viewport_checkbox.value:
                        for client in server.get_clients().values():
                            client.camera.wxyz = pose.rotation().wxyz
                            client.camera.position = pose.translation()
                            client.camera.fov = fov
                        if apply_transform_checkbox:
                            apply_transform()
                    elif apply_transform_checkbox.value:
                        apply_transform()
                        viewer.rerender_for_all_client()

            return self.preview_frame_slider

        @attach_viewport_checkbox.on_update
        def _(_) -> None:
            if not attach_viewport_checkbox.value:
                for client in server.get_clients().values():
                    client.camera.fov = fov_degrees.value

        self.preview_frame_slider = add_preview_frame_slider()

        @self.duration_number.on_update
        @self.framerate_number.on_update
        def _(_) -> None:
            # nonlocal preview_frame_slider
            old = self.preview_frame_slider
            assert old is not None

            self.preview_frame_slider = add_preview_frame_slider()
            if self.preview_frame_slider is not None:
                old.remove()
            else:
                self.preview_frame_slider = old

        # Play the camera trajectory when the play button is pressed.
        @play_button.on_click
        def _(_) -> None:
            play_button.visible = False
            pause_button.visible = True

            def play() -> None:
                while not play_button.visible:
                    max_frame = int(self.framerate_number.value * self.duration_number.value)
                    if max_frame > 0:
                        assert self.preview_frame_slider is not None
                        self.preview_frame_slider.value = (self.preview_frame_slider.value + 1) % max_frame
                    time.sleep(1.0 / self.framerate_number.value)
            threading.Thread(target=play).start()

        # Play the camera trajectory when the play button is pressed.
        @pause_button.on_click
        def _(_) -> None:
            play_button.visible = True
            pause_button.visible = False


        with server.gui.add_folder("Preview Options"):
            # set the initial value to the current date-time string
            now = datetime.now()
            render_name_text = server.gui.add_text(
                "path name", initial_value=now.strftime("%Y-%m-%d-%H-%M-%S"), hint="Name of the render"
            )
            render_button = server.gui.add_button(
                "Save trajectory paths",
                color="green",
                icon=viser.Icon.FILE_EXPORT,
                hint="Generate the ns-render command for rendering the camera path.",
            )

            def make_json_data(event):
                print("------------ make_json_data ------------")
                print(type(event))

                assert event.client is not None

                num_frames = int(self.framerate_number.value * self.duration_number.value)
                json_data = {}
                keyframes = []

                for keyframe, dummy in camera_path._keyframes.values():
                    pose = vtf.SE3.from_rotation_and_translation(
                        vtf.SO3(keyframe.wxyz) @ vtf.SO3.from_x_radians(np.pi),
                        keyframe.position,
                    )
                    keyframes.append(
                        {
                            "matrix": pose.as_matrix().flatten().tolist(),
                            "fov": np.rad2deg(keyframe.override_fov_value)
                            if keyframe.override_fov_enabled
                            else fov_degrees.value,
                            "aspect": keyframe.aspect,
                            "enable_model_transform": keyframe.enable_model_transform,
                            "model_sizes": keyframe.model_sizes,
                            "model_poses": [i.to_dict() for i in keyframe.model_poses],
                        }
                    )
                json_data["keyframes"] = keyframes
                json_data["camera_type"] = camera_type.value.lower()
                json_data["render_height"] = resolution.value[1]
                json_data["render_width"] = resolution.value[0]
                json_data["fps"] = self.framerate_number.value
                json_data["seconds"] = self.duration_number.value
                json_data["is_cycle"] = loop.value
                json_data["smoothness_value"] = smoothness.value
                json_data["background_color"] = background_color
                json_data["sh_degree"] = sh_degree

                # now populate the camera path:
                camera_path_list = []
                for i in range(num_frames):
                    maybe_pose_and_fov = camera_path.interpolate_pose_and_fov(i / num_frames)
                    if maybe_pose_and_fov is None:
                        return
                    pose, fov, model_sizes, model_poses = maybe_pose_and_fov
                    # rotate the axis of the camera 180 about x axis
                    pose = vtf.SE3.from_rotation_and_translation(
                        pose.rotation() @ vtf.SO3.from_x_radians(np.pi),
                        pose.translation(),
                    )
                    camera_path_list.append(
                        {
                            "camera_to_world": pose.as_matrix().flatten().tolist(),
                            "fov": np.rad2deg(fov),
                            "aspect": resolution.value[0] / resolution.value[1],
                            "model_sizes": np.asarray(model_sizes).tolist(),
                            "model_poses": [{
                                "wxyz": i["wxyz"].tolist(),
                                "position": i["position"].tolist(),
                            } for i in model_poses],
                        }
                    )
                json_data["camera_path"] = camera_path_list
                self.json_data = json_data

            @render_button.on_click
            def _(event: viser.GuiEvent) -> None:
                make_json_data(event)
                json_data = self.json_data
                # now write the json file
                json_outfile = datapath / "camera_paths" / f"{render_name_text.value}.json"
                json_outfile.parent.mkdir(parents=True, exist_ok=True)
                with open(json_outfile.absolute(), "w") as outfile:
                    json.dump(json_data, outfile, indent=4, ensure_ascii=False)

                ## Make render! 
                # now show the command
                with event.client.gui.add_modal("Render Command") as modal:
                    dataname = datapath.name
                    event.client.gui.add_markdown(
                        "\n".join(
                            [
                                "Your camera path is saved in: ",
                                "",
                                f"{json_outfile.absolute()}",
                            ]
                        )
                    )
                    close_button = event.client.gui.add_button("Close")

                    @close_button.on_click
                    def _(_) -> None:
                        modal.close()

            def make_cameras(event):
                print("------------ make_cameras ------------")
                print(type(event))
                assert event.client is not None
                num_frames = int(self.framerate_number.value * self.duration_number.value)
                preview_cameras = {}
                preview_cameras["fps"] = self.framerate_number.value

                # now populate the camera path:
                camera_path_list = []
                for i in range(num_frames):
                    maybe_pose_and_fov = camera_path.interpolate_pose_and_fov(i / num_frames)
                    if maybe_pose_and_fov is None:
                        return
                    pose, fov, model_sizes, model_poses = maybe_pose_and_fov
                    camera_path_list.append(
                        {
                            "fov": np.rad2deg(fov),
                            "aspect": resolution.value[0] / resolution.value[1],
                            "model_sizes": np.asarray(model_sizes).tolist(),
                            "wxyz": pose.rotation().wxyz,
                            "position":pose.translation(),
                        }
                    )
                preview_cameras["camera_path"] = camera_path_list
                self.preview_cameras = preview_cameras

            self.preview_button = server.gui.add_button(
                "Preview play", 
                color="green",
                icon = viser.Icon.PLAYER_PLAY,
            )
            @self.preview_button.on_click
            def _(event: viser.GuiEvent) -> None:
                make_cameras(event)
                self.play_preview=True
                self.preview_button.visible = False 
                self.preview_pause.visible = True 
                self.STOP.visible = True 

            self.preview_pause = server.gui.add_button(
                "Preview pause", 
                color="red",
                icon = viser.Icon.PLAYER_PAUSE,
                visible=False,
            )
            @self.preview_pause.on_click
            def _(event: viser.GuiEvent) -> None:
                make_cameras(event)
                self.preview_pause.visible = False 
                self.preview_button.visible = True

            self.STOP = server.gui.add_button(
                "STOP", 
                color="red",
                icon = viser.Icon.PLAYER_STOP,
                visible=False,
            )
            @self.STOP.on_click
            def _(event: viser.GuiEvent) -> None:
                make_cameras(event)
                self.STOP.visible = False
                self.preview_pause.visible = False 
                self.preview_button.visible = True

            camera_path = CameraPath(server, viewer)
            camera_path.default_fov = fov_degrees.value / 180.0 * np.pi

            transform_controls: list[viser.SceneNodeHandle] = []