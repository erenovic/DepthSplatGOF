#include "torch_interface.h"
#include "../hierarchy_loader.h"
#include "../hierarchy_writer.h"
#include "../traversal.h"
#include "../runtime_switching.h"
#include "../common.h"
#include "../types.h"
#include "../PointbasedKdTreeGenerator.h"
#include "../ClusterMerger.h"
// #include "../populate_gaussians.h"


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
LoadHierarchy(std::string filename) {
	HierarchyLoader loader;
	
	std::vector<Eigen::Vector3f> pos;
	std::vector<SHs> shs;
	std::vector<float> alphas;
	std::vector<Eigen::Vector3f> scales;
	std::vector<Eigen::Vector4f> rot;
	std::vector<Node> nodes;
	std::vector<Box> boxes;
	
	loader.load(filename.c_str(), pos, shs, alphas, scales, rot, nodes, boxes);
	
	int P = pos.size();
	
	torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
	torch::Tensor pos_tensor = torch::from_blob(pos.data(), {P, 3}, options).clone();
	torch::Tensor shs_tensor = torch::from_blob(shs.data(), {P, 16, 3}, options).clone();
	torch::Tensor alpha_tensor = torch::from_blob(alphas.data(), {P, 1}, options).clone();
	torch::Tensor scale_tensor = torch::from_blob(scales.data(), {P, 3}, options).clone();
	torch::Tensor rot_tensor = torch::from_blob(rot.data(), {P, 4}, options).clone();
	
	int N = nodes.size();
	torch::TensorOptions intoptions = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
	
	torch::Tensor nodes_tensor = torch::from_blob(nodes.data(), {N, 7}, intoptions).clone();
	torch::Tensor box_tensor = torch::from_blob(boxes.data(), {N, 2, 4}, options).clone();
	
	return std::make_tuple(pos_tensor, shs_tensor, alpha_tensor, scale_tensor, rot_tensor, nodes_tensor, box_tensor);
}


void WriteHierarchy(
	std::string filename,
	torch::Tensor& pos,
	torch::Tensor& shs,
	torch::Tensor& opacities,
	torch::Tensor& log_scales,
	torch::Tensor& rotations,
	torch::Tensor& nodes,
	torch::Tensor& boxes
) {
	HierarchyWriter writer;
	
	int allP = pos.size(0);
	int allN = nodes.size(0);
	
	writer.write(
		filename.c_str(),
		allP,
		allN,
		(Eigen::Vector3f*)pos.cpu().contiguous().data_ptr<float>(),
		(SHs*)shs.cpu().contiguous().data_ptr<float>(),
		opacities.cpu().contiguous().data_ptr<float>(),
		(Eigen::Vector3f*)log_scales.cpu().contiguous().data_ptr<float>(),
		(Eigen::Vector4f*)rotations.cpu().contiguous().data_ptr<float>(),
		(Node*)nodes.cpu().contiguous().data_ptr<int>(),
		(Box*)boxes.cpu().contiguous().data_ptr<float>()
	);
}


torch::Tensor
ExpandToTarget(torch::Tensor& nodes, int target) {
	std::vector<int> indices = Traversal::expandToTarget((Node*)nodes.cpu().contiguous().data_ptr<int>(), target);
	torch::TensorOptions intoptions = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
	return torch::from_blob(indices.data(), {(int)indices.size()}, intoptions).clone();
}

int ExpandToSize(
	torch::Tensor& nodes, 
	torch::Tensor& boxes, 
	float size, 
	torch::Tensor& viewpoint, 
	torch::Tensor& viewdir, 
	torch::Tensor& render_indices,
	torch::Tensor& parent_indices,
	torch::Tensor& nodes_for_render_indices
) {
	return Switching::expandToSize(
	nodes.size(0), 
	size,
	nodes.contiguous().data_ptr<int>(), 
	boxes.contiguous().data_ptr<float>(),
	viewpoint.contiguous().data_ptr<float>(),
	viewdir.data_ptr<float>()[0], viewdir.data_ptr<float>()[1], viewdir.data_ptr<float>()[2],
	render_indices.contiguous().data_ptr<int>(),
	nullptr,
	parent_indices.contiguous().data_ptr<int>(),
	nodes_for_render_indices.contiguous().data_ptr<int>());
}


void GetTsIndexed(
	torch::Tensor& indices,
	float size,
	torch::Tensor& nodes,
	torch::Tensor& boxes,
	torch::Tensor& viewpoint, 
	torch::Tensor& viewdir, 
	torch::Tensor& ts,
	torch::Tensor& num_kids
) {
	Switching::getTsIndexed(
	indices.size(0),
	indices.contiguous().data_ptr<int>(),
	size,
	nodes.contiguous().data_ptr<int>(), 
	boxes.contiguous().data_ptr<float>(),
	viewpoint.data_ptr<float>()[0], viewpoint.data_ptr<float>()[1], viewpoint.data_ptr<float>()[2],
	viewdir.data_ptr<float>()[0], viewdir.data_ptr<float>()[1], viewdir.data_ptr<float>()[2],
	ts.contiguous().data_ptr<float>(),
	num_kids.contiguous().data_ptr<int>(), 0);
}


void recExpandUntilTargetDepth(ExplicitTreeNode* node, std::vector<Gaussian>& target_gaussians, int target) {
	// Starts from the root node, traverses down until reaches the target depth
	// and appends the indices of the nodes at the target depth to the `indices` vector.
	if (node->depth == target) {
		for (auto& g : node->merged) {
			target_gaussians.push_back(g);
		}
		return;
	}

	for (auto& child : node->children) {
		recExpandUntilTargetDepth(child, target_gaussians, target);
	}
}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
CreateHierarchyAndMerge(
	torch::Tensor& pos,
	torch::Tensor& shs,
	torch::Tensor& opacities,
	torch::Tensor& scales,
	torch::Tensor& rotations,
	int target_depth
) {
	// Determine the device of the input tensors
	auto device = pos.device();
	
	std::vector<Gaussian> gaussians;
	
	// 1. Load Gaussians
	std::cout << "Loading Gaussians" << std::endl;
	int count = pos.size(0);
	gaussians.resize(count);

	float* position = pos.to(torch::kCPU).contiguous().data_ptr<float>(); // [count, 3]
	float* spherical_harmonic = shs.to(torch::kCPU).contiguous().data_ptr<float>(); // [count, 3, 25]
	float* opacity = opacities.to(torch::kCPU).contiguous().data_ptr<float>(); // [count]
	float* scale = scales.to(torch::kCPU).contiguous().data_ptr<float>(); // [count, 3]
	float* rotation = rotations.to(torch::kCPU).contiguous().data_ptr<float>(); // [count, 4]

	for (int i = 0; i < gaussians.size(); i++)
	{
		Gaussian& g = gaussians[i];
		
		g.opacity = opacity[i];
		g.position = Eigen::Vector3f(position[i * 3], position[i * 3 + 1], position[i * 3 + 2]);
		g.rotation = Eigen::Vector4f(rotation[i * 4], rotation[i * 4 + 1], rotation[i * 4 + 2], rotation[i * 4 + 3]);
		g.scale = Eigen::Vector3f(scale[i * 3], scale[i * 3 + 1], scale[i * 3 + 2]);
		
		// // NOTE: Check if loaded spherical harmonics are correct!
		// for (int j = 0; j < 3; j++) { // For each channel (R, G, B)
		// 	for (int k = 0; k < 25; k++) { // For each SH coefficient
		// 		g.shs[j * 25 + k] = spherical_harmonic[i * (3 * 25) + j * 25 + k];
		// 	}
		// }
		std::copy(
			spherical_harmonic + i * (3 * 25), 
			spherical_harmonic + (i + 1) * (3 * 25), 
			g.shs.begin()
		);

		computeCovariance(g.scale, g.rotation, g.covariance);
	}

	// 2. Generate Hierarchy
	std::cout << "Generating Hierarchy" << std::endl;
	PointbasedKdTreeGenerator generator;
	auto root = generator.generate(gaussians);

	// 3. Merge Gaussians
	std::cout << "Merging Gaussians" << std::endl;
	ClusterMerger merger;
	merger.merge(root, gaussians);

	// 4. Traverse until target `depth` level and return merged Gaussians at `depth`
	std::cout << "Traversing to chosen depth" << std::endl;
	
	printf("Root depth: %d\n", root->depth);

	if (target_depth > root->depth) {
		throw std::runtime_error("Target depth is greater than the root depth!");
	}

	std::vector<Gaussian> target_gaussians;
	recExpandUntilTargetDepth(root, target_gaussians, target_depth);

	// 5. Return the merged Gaussians at the target depth
	std::cout << "Returning merged Gaussians at target depth" << std::endl;
	int P = target_gaussians.size();
	
	// Prepare raw data buffers
	std::vector<float> _positions(3 * P);
	std::vector<float> _shs(3 * 25 * P);
	std::vector<float> _opacities(P);
	std::vector<float> _scales(3 * P);
	std::vector<float> _rotations(4 * P);

	// Populate raw data
	for (int i = 0; i < P; i++) {
		const Gaussian& g = target_gaussians[i];

		// Position
		_positions[i * 3 + 0] = g.position.x();
		_positions[i * 3 + 1] = g.position.y();
		_positions[i * 3 + 2] = g.position.z();

		// SH coefficients
		std::copy(g.shs.begin(), g.shs.end(), _shs.begin() + i * 75); // 3 * 25 = 75

		// Opacity
		_opacities[i] = g.opacity;

		// Scale
		_scales[i * 3 + 0] = g.scale.x();
		_scales[i * 3 + 1] = g.scale.y();
		_scales[i * 3 + 2] = g.scale.z();

		// Rotation (Quaternion)
		_rotations[i * 4 + 0] = g.rotation.w();
		_rotations[i * 4 + 1] = g.rotation.x();
		_rotations[i * 4 + 2] = g.rotation.y();
		_rotations[i * 4 + 3] = g.rotation.z();
	}

	// Create tensors from raw data
	torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
	torch::Tensor pos_tensor = torch::from_blob(_positions.data(), {P, 3}, options).clone();
	torch::Tensor shs_tensor = torch::from_blob(_shs.data(), {P, 3, 25}, options).clone();
	torch::Tensor opacity_tensor = torch::from_blob(_opacities.data(), {P}, options).clone();
	torch::Tensor scale_tensor = torch::from_blob(_scales.data(), {P, 3}, options).clone();
	torch::Tensor rot_tensor = torch::from_blob(_rotations.data(), {P, 4}, options).clone();

	return std::make_tuple(
		pos_tensor, 
		shs_tensor, 
		opacity_tensor, 
		scale_tensor, 
		rot_tensor
	);
}