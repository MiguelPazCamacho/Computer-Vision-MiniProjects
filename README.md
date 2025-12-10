# Computer-Vision-MiniProjects

In this repository, you will find mini-projects that I devoloped for the Computer Vision class. I added comments in each notebook and python file, but they are in Spanish.

The first two mini-projects are realated to geometric analysis in 3D meshes, and the following ones focus on stereo vision analysis.

Below is a summary of each mini-project.

## MiniProject-2 (MP-2)

In this mini-project, I completed three tasks related to geometric analysis in 3D meshes:
* Task 1: The program calculates the mixed Voronoi area for each vertex in the Mesh. 
* Task 2: The program computes the Gaussian curvature for each vertex in the Mesh, and then colorizes the mesh based on the curvature values.
* Task 3: Each object in the seats directory is classified by its number of holes using Euler’s characteristic, defined as $$ 1 - \frac{V-E+T}{2}, $$ where V is the number of Vertices, E is the number of Edges, and T is the number of Triangles.

In the following figure, you can see the result of task 2.

![](CV-MP-2/ResFace.png)

For this mini-project, I used the following libraries: `pymeshlab`, `numpy`, `os`.


## MiniProject-3 (MP-3)

In this mini-project, I completed three tasks related to geometric deformations in 3D meshes.

* Task 1 (T1): The program applies Unsharp Masking to enhance the mesh. ![](CV-MP-3/mesh_enhanced.png)

* Task 2 (T2): The program performs the opposite operation: mesh smoothing using Mean Curvature Flow. To compare the smoothed mesh with the original one, a colorization function computes the mean curvature and visualizes both meshes with curvature-based colors. ![](CV-MP-3/mesh_mean_curvature.png) ![](CV-MP-3/mesh_smoothed_mean_curvature.png)

* Task 3 (T3): The program performs frequency transfer between two meshes. The algorithm computes the Beltrami-Laplace operators of the meshes, then the symetric opperator is obteined by $$H=-\frac{1}{2}(L+L^T).$$ From $H_1$ and $H_2$ we obtain their eigenvalues and eigenvectors, and perform a basis transformation $$\alpha = \Phi^Tv$$ using the first $1$ to $K$ coefficients from the first mesh and the coefficients from $K$ to $N$ from the second mesh.
In the following figures, you can see the frequency transfer between the sphere and the torus. ![](CV-MP-3/torus.png)


For this mini-project, I used the following libraries: `pymeshlab`, `numpy`, `copy`, `scipy`.

## MiniProject-4 (MP-4)

In this mini-project, I implemented a future detection and matching system between two stereo images using OpenCV. I used the **8-point RANSAC** algorithm to match the detected features between both images, analyze their correspondences, and visualize the resulting matches.

In the following figures, you can see the future detection and matching process.

![](CV-MP-4/Res1Shark.png)

![](CV-MP-4/Res2Shark.png)


![](CV-MP-4/Res1Globe.png)

![](CV-MP-4/Res2Globe.png)

For this mini-project, I used the following libraries: `cv2`, `numpy`, `copy`, `matplotlib`.



## MiniProject-5 (MP-5)

In this mini-project, I implemented the belief propagation algorithm, whose its goal is to compute the marginal probabilities of each node in the network. The algorithm receives two stereo images, and its output is a disparity map where each pixel is assigned the disparity that minimizes the sum of its data cost (SAD or SSD) and the smoothness cost imposed by its neighbors.

In the following figures, you can see the resulting disparity map.

![](CV-MP-5/res1.png)

![](CV-MP-5/res2.png)

![](CV-MP-5/res3.png)

For this mini-project, I used the following libraries: `cv2`, `numpy`, `imageio`, `numba`, `PIL`, `scipy`, `matplotlib`.

## MiniProject-6 (MP-6)

In this mini-project, I implemented the Direct Linear Transformation (DLT) method for reconstructing a 3D point from multiple 2D views (projections). I also evaluated the robustness of this method by introducing noise into the original 3D coordinates and analyzing its impact on the reconstruction accuracy.

The results show that the accuracy of the 3D reconstruction using DLT is directly affected by the level of noise added to the 3D coordinates.

For this mini-project, I used the following libraries: `cv2`, `numpy`, `imageio`, `numba`, `PIL`, `scipy`, `matplotlib`.


## Acknowledgments

These mini-projects were developed using concepts and guidance from the course *Computer Vision II* by T. Batard (CIMAT) and J.-B. Hayet (CIMAT).  
