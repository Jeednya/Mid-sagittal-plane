import open3d as o3d
import numpy as np
import copy

fractionlow1 =0.52
fractionhigh1 =0.45
pcd=o3d.io.read_point_cloud("b0001_250000.pcd")

def pick_points(pcd):
    print("")
    print(
        "1) Please pick at least three correspondences using [shift + left click]"
    )
    print("   Press [shift + right click] to undo point picking")
    print("2) After picking points, press 'Q' to close the window")
    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window()
    vis.add_geometry(pcd)
    vis.run()  # user picks points
    vis.destroy_window()
    print("")
    return vis.get_picked_points()


def get_knn_indices(point_cloud, point_index, k=50):
    """
    Get the indices of k nearest neighbors for a point in the point cloud.
    
    Args:
        point_cloud: An Open3D point cloud object
        point_index: Index of the query point in the point cloud
        k: Number of nearest neighbors to find (default: 30)
        
    Returns:
        List of indices of the k nearest neighbors (excluding the query point itself)
    """
    # Create a KDTree from the point cloud
    pcd_tree = o3d.geometry.KDTreeFlann(point_cloud)
    
    # Find the k+1 nearest neighbors (including the query point itself)
    [k_found, idx, _] = pcd_tree.search_knn_vector_3d(point_cloud.points[point_index], k + 1)
    
    # Return the indices of the neighbors (including the query point itself)
    return idx[0:]

'''Estimate the curvature of the point cloud and visualize the reduced point cloud'''
def curvature_estimation(pointcloud, fractionlow, fractionhigh, N_indice, OP_indice, t_indice, knn=50):
    # Estimate the covariance matrix for each point in the point cloud
    cov = np.asarray(pointcloud.estimate_point_covariances(pointcloud, search_param=o3d.geometry.KDTreeSearchParamKNN(knn=knn)))
    
    # Initialize an array to store the curvature values
    curvatures = np.zeros((len(cov), 1))
    
    # Compute the curvature for each point based on the eigenvalues of the covariance matrix
    for i in range(len(cov)):
        eigen, vect = np.linalg.eigh(cov[i])
        curve = eigen[0] / (eigen[0] + eigen[1] + eigen[2])
        curvatures[i] = curve
    curvatures = np.asarray(curvatures)

    sort_indice= np.argsort(curvatures, axis=0)[::-1]
    num_points_low= int(len(curvatures) * fractionlow)
    num_points_high= int(len(curvatures) * fractionhigh)
    selected_indices = sort_indice[num_points_high:num_points_low]

    P_n = get_knn_indices(pointcloud, N_indice)
    p_op = get_knn_indices(pointcloud, OP_indice)
    p_t = get_knn_indices(pointcloud, t_indice)
    
    selected_indices = np.append(selected_indices, p_t)
    selected_indices = np.append(selected_indices, P_n)
    selected_indices = np.append(selected_indices, p_op)
    selected_indices = np.unique(selected_indices)



    selected_points = pointcloud.select_by_index(selected_indices)

    point_nasion = np.where(selected_indices == N_indice)[0]
    point_occpiptal = np.where(selected_indices == OP_indice)[0]
    point_t = np.where(selected_indices == t_indice)[0]



    o3d.visualization.draw_geometries([selected_points])

    return selected_points, point_nasion, point_occpiptal, point_t

pickpoints = pick_points(pcd)
N_indice = pickpoints[0]
OP_indice = pickpoints[1]
z_max_index = np.argmax(np.asarray(pcd.points)[:,2])

pcr1, NasionI, occipitalI, TopI= curvature_estimation(pcd, fractionlow1, fractionhigh1, N_indice, OP_indice, z_max_index, knn=50)
print("NasionI", NasionI)
print("occipitalI", occipitalI)
print("TopI", TopI)

aabb = pcr1.get_axis_aligned_bounding_box()
aabb.color = (1, 0, 0)

boxp=aabb.get_box_points()
print(*boxp)

center= pcr1.get_center()
print(center)

def calculate_cube_properties(coordinates):
    # Separate into X, Y, and Z arrays
    x_coords = coordinates[:, 0]
    y_coords = coordinates[:, 1]
    z_coords = coordinates[:, 2]

    #print(x_coords)
    #print(z_coords)
    #print(y_coords)

    # Calculate average of X coordinates
    x_avg = np.mean(x_coords)
    
    # Extract and sort the two distinct Y values
    y_values = [np.max(y_coords), np.min(y_coords)]
    #print(y_values)
    
    # Find the maximum Z coordinate
    max_z = np.max(z_coords)
    
    # Return structured result
    return np.asarray([[x_avg, y_values[0], max_z], [x_avg, y_values[1], max_z]])

mirrorpoints1=calculate_cube_properties(np.asarray(boxp))

def mirror_using_three_points(pcd, pt1, pt2, pt3):
    """
    Mirror point cloud across a plane defined by three points
    :param pcd: Original point cloud (o3d.geometry.PointCloud)
    :param pt1: First point defining the plane (np.array[x,y,z])
    :param pt2: Second point defining the plane
    :param pt3: Third point defining the plane
    :return: Mirrored point cloud
    """
    # Convert points to numpy arrays if needed
    p1 = np.asarray(pt1)
    p2 = np.asarray(pt2)
    p3 = np.asarray(pt3)
    
    # Calculate vectors and normal
    v1 = p2 - p1
    v2 = p3 - p1
    normal = np.cross(v1, v2)
    normal_norm = normal / np.linalg.norm(normal)
    
    # Create reflection matrix
    R = np.eye(3) - 2 * np.outer(normal_norm, normal_norm)
    t = 2 * np.dot(normal_norm, p1) * normal_norm
    
    # Build 4x4 transformation matrix
    transform = np.eye(4)
    transform[:3, :3] = R
    transform[:3, 3] = t
    
    # Apply transformation
    mirrored_pcd = copy.deepcopy(pcd)
    mirrored_pcd.transform(transform)
    
    return mirrored_pcd

mirrored = mirror_using_three_points(pcr1,
                                   mirrorpoints1[0],
                                   mirrorpoints1[1],
                                   center)
mirrored.paint_uniform_color([1, 0, 0])
pcr1.paint_uniform_color([0, 1 , 1])  # Color the mirrored points red

coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
o3d.visualization.draw_geometries([pcr1, mirrored, coord_frame],
                                window_name="3-Point Plane Mirroring",
                                zoom=0.8,
                                front=[-0.5, -0.3, -0.8],
                                lookat=[0.5, 0.5, 0.5])

def draw_registration_result(source, target, transformation):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp],
                                      zoom=0.4559,
                                      front=[0.6452, -0.3036, -0.7011],
                                      lookat=[1.9892, 2.0208, 1.8945],
                                      up=[-0.2779, -0.9482, 0.1556])
    
def register_via_correspondences(source, target, source_points, target_points):
    corr = np.zeros((len(source_points), 2))
    corr[:, 0] = source_points
    corr[:, 1] = target_points
    # estimate rough transformation using correspondences
    print("Compute a rough transform using the correspondences given by user")
    p2p = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    trans_init = p2p.compute_transformation(source, target,
                                            o3d.utility.Vector2iVector(corr))
    # point-to-point ICP for refinement
    print("Perform point-to-point ICP refinement")
    threshold = 0.02  # 3cm distance threshold
    reg_p2p = o3d.pipelines.registration.registration_icp(
        source, target, threshold, trans_init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint())
    print(reg_p2p)
    draw_registration_result(source, target, reg_p2p.transformation)

    print("Transformation is:", reg_p2p.transformation)
    return reg_p2p.transformation

reg_list = [NasionI[0], occipitalI[0], TopI[0]]
transform = register_via_correspondences(mirrored, pcr1, reg_list, reg_list)
\end{verbatim}

\section{Feature importance}
\begin{verbatim}
import open3d as o3d
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from tqdm import tqdm
from scipy.spatial import cKDTree
import logging
from sklearn.ensemble import RandomForestClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
import matplotlib.pyplot as plt
import shap

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EPSILON = 1e-12
MIN_NEIGHBORS = 3
K_EXPANSION = 100  # Number of neighbors to label around each ground truth point


def compute_geometric_features(points: np.ndarray, 
                              radius: float = 0.1, 
                              k_neighbors: int = 50, 
                              n_jobs: int = -1) -> pd.DataFrame:
    """Compute geometric features using SciPy's cKDTree for efficient neighbor searches"""
    tree = cKDTree(points)
    feature_columns = [
        'linearity', 'planarity', 'sphericity', 
        'surface_variation', 'verticality', 
        'anisotropy', 'omnivariance', 'eigentropy', 
        'curvature'
    ]

    def _process_point(i: int) -> dict:
        try:
            # Neighbor search with fallback
            idx = tree.query_ball_point(points[i], radius)
            if len(idx) < MIN_NEIGHBORS:
                _, idx = tree.query(points[i], k=k_neighbors)
                
            neighborhood = points[idx]
            if len(neighborhood) < MIN_NEIGHBORS:
                return {k: np.nan for k in feature_columns}

            # Covariance matrix computation
            cov = np.cov(neighborhood.T, bias=True)
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            eigenvalues = np.sort(eigenvalues)[::-1] + EPSILON
            sum_lambda = eigenvalues.sum()
            
            # Geometric feature calculations
            return {
                'linearity': (eigenvalues[0] - eigenvalues[1]) / eigenvalues[0],
                'planarity': (eigenvalues[1] - eigenvalues[2]) / eigenvalues[0],
                'sphericity': eigenvalues[2] / eigenvalues[0],
                'surface_variation': eigenvalues[2] / sum_lambda,
                'verticality': 1 - abs(eigenvectors[2, 2]),  # Z-component of normal vector
                'anisotropy': (eigenvalues[0] - eigenvalues[2]) / eigenvalues[0],
                'omnivariance': (np.prod(eigenvalues)) ** (1/3),
                'eigentropy': -np.sum((eigenvalues/sum_lambda) * np.log(eigenvalues/sum_lambda)),
                'curvature': eigenvalues[2] / sum_lambda
            }
        except Exception as e:
            logger.debug(f"Point {i} error: {str(e)}")
            return {k: np.nan for k in feature_columns}

    # Parallel execution with progress bar
    results = Parallel(n_jobs=n_jobs)(
        delayed(_process_point)(i) 
        for i in tqdm(range(len(points)), desc=f"Extracting features (r={radius}m)")
    )
    
    return pd.DataFrame(results).astype(np.float32)


def multi_scale_feature_extraction(point_cloud: o3d.geometry.PointCloud, 
                                  scales: list = [0.05, 0.01, 0.02], 
                                  n_jobs: int = -1) -> pd.DataFrame:
    """Multi-scale feature extraction with automatic scale-specific column naming"""
    points = np.asarray(point_cloud.points).astype(np.float32)
    all_features = []

    for scale in scales:
        logger.info(f"Processing scale {scale:.2f}m")
        features = compute_geometric_features(points, radius=scale, n_jobs=n_jobs)
        features.columns = [f"{col}_{scale:.2f}m" for col in features.columns]
        all_features.append(features)
    
    return pd.concat(all_features, axis=1)

def prepare_ml_data_multi_cloud(file_list: list, 
                              gt_indices_list: list, 
                              scales: list = [0.05, 0.01, 0.02], 
                              n_jobs: int = -1) -> tuple:
    all_features, all_labels, all_cloud_ids = [], [], []

    for cloud_id, (file_path, gt_indices) in enumerate(zip(file_list, gt_indices_list)):
        logger.info(f"Processing cloud {cloud_id+1}/{len(file_list)}: {file_path}")
        
        cloud = o3d.io.read_point_cloud(file_path)
        original_points = np.asarray(cloud.points)
        
        # Create extended labels using KNN
        tree = cKDTree(original_points)
        extended_labels = np.zeros(len(original_points), dtype=np.int8)
        
        for idx in gt_indices:
            distances, neighbors = tree.query(original_points[idx], k=K_EXPANSION)
            extended_labels[neighbors] = 1

        labels = np.clip(extended_labels, 0, 1)
        features = multi_scale_feature_extraction(cloud, scales=scales, n_jobs=n_jobs)
        
        valid_mask = features.notna().all(axis=1)
        features = features[valid_mask].reset_index(drop=True)
        labels = labels[valid_mask]
        
        all_features.append(features)
        all_labels.append(labels)
        all_cloud_ids.append(np.full(len(features), cloud_id))

    features_df = pd.concat(all_features, axis=0).reset_index(drop=True)
    labels_array = np.concatenate(all_labels)
    cloud_ids_array = np.concatenate(all_cloud_ids)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features_df)
    
    ml_data = pd.DataFrame(scaled_features, columns=features_df.columns)
    ml_data['label'] = labels_array
    ml_data['cloud_id'] = cloud_ids_array
    
    return ml_data.astype(np.float32), labels_array, cloud_ids_array

def train_model(X_train, y_train):
    model = BalancedRandomForestClassifier(
        n_estimators=300,
        sampling_strategy='auto',
        replacement=True,
        class_weight='balanced_subsample',
        max_samples=0.7,
        min_samples_leaf=25,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model

def analyze_features(model, feature_names, X_sample):
    # Feature importance with uncertainty
    importances = model.feature_importances_
    std = np.std([tree.feature_importances_ for tree in model.estimators_], axis=0)
    
    # Create feature importance DataFrame
    fi_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances,
        'std': std
    }).sort_values('importance', ascending=False)
    
    # Multi-scale analysis using feature name patterns
    scale_stats = fi_df.groupby(
        fi_df['feature'].str.extract(r'_(\d\.\d{2}m)', expand=False)
    ).agg({'importance': ['mean', 'sum']})
    
    # Rename columns for clarity
    scale_stats.columns = ['mean_importance', 'total_importance']
    scale_stats = scale_stats.sort_values('total_importance', ascending=False)
    
    # Visualize scale contributions
    plt.figure(figsize=(10, 6))
    scale_stats['total_importance'].plot(kind='bar', 
                                        color='skyblue',
                                        edgecolor='black',
                                        title='Total Feature Importance by Scale')
    plt.ylabel('Cumulative Importance')
    plt.xlabel('Scale (meters)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    return fi_df, scale_stats



def visualize_results(fi_df, scale_stats):
    plt.figure(figsize=(15,10))
    fi_df.plot(x='feature', y='importance', kind='barh', 
               xerr='std', capsize=4, alpha=0.7)
    plt.title("Feature Importance with Standard Deviation")
    plt.xlabel("Mean Decrease in Impurity")
    plt.tight_layout()
    
    print("\nFeature importance by scale:")
    print(scale_stats)


if __name__ == "__main__":
    file_list = [] # Your file list
    
    gt_indices_list = [] # Your ground truth indices
    
    ml_data, labels, cloud_ids = prepare_ml_data_multi_cloud(
        file_list,
        gt_indices_list,
        scales=[0.01, 0.02, 0.05],
        n_jobs=8
    )
    
    X = ml_data.drop(['label', 'cloud_id'], axis=1)
    y = ml_data['label']
    
    model = train_model(X, y)
    fi_df, scale_stats = analyze_features(model, X.columns, X.sample(1000)) 
    visualize_results(fi_df, scale_stats)
    
    ml_data.to_csv('enhanced_point_cloud_dataset.csv', index=False)
    logger.info("Pipeline executed successfully")
