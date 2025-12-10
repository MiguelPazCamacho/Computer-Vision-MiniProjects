import pymeshlab as ml
import numpy as np
import copy


#Vision 2
#Tarea 3 Ej2
#Miguel Angel Paz Camacho

#Funcion para obter el angulo formado por los segmentos AB,CB
# para obtener el angulo del punto B
def get_angle(A,B,C):
    AB= A-B
    CB= C-B
    return np.arccos(np.dot(AB,CB)/(np.linalg.norm(AB)*np.linalg.norm(CB)))

#Funcion para obtener el area del triangulo
def triangle_area(P,Q,R):
    A=Q-P
    B=R-P
    AB=np.cross(A,B)
    return np.linalg.norm(AB)/2


#Funcion para determinar que clase de triangulo tenemos
#y devolvemos el area correspondiente de dicho caso
def mixed_Voronoi_triangle(P,Q,R):
    #Calculamos los angulos
    angle_Q = get_angle(P, Q, R)
    angle_R = get_angle(P, R, Q)
    angle_P = np.pi - (angle_Q+angle_R)

    if(max(angle_P,angle_Q,angle_R)<np.pi/2):
        #Triangulo no obtuso
        PR = np.linalg.norm(P - R)
        PQ = np.linalg.norm(P - Q)
        cot_Q = 1/np.tan(angle_Q)
        cot_R = 1/np.tan(angle_R)
        return (PR**2 * cot_Q + PQ**2 * cot_R)/8
    else:
        #Triangulo obtuso
        if(np.pi/2 < angle_P):
            #Angulo de P es obtuso
            return triangle_area(P, Q, R)/2
        else:
            #Angulo de P no obtuso
            return triangle_area(P, Q, R)/4



#Funcion para obtener la suma de angulos contangentes 
#recibe un arreglo de dos triangulos T y los lados de referencia
#P y Q
def get_cot_angle(mesh,T,P,Q):

    vertices =np.array(mesh.vertex_matrix())
    triangles = np.array(mesh.face_matrix())

    #Obtenemos los lados que no son P y Q de los triangulos
    R0 = np.setdiff1d(triangles[T[0]], triangles[T[1]])[0]
    R1 = np.setdiff1d(triangles[T[1]], triangles[T[0]])[0]

    #print(R0)
    #print(R1)

    #Obtenemos los angulos
    angle_beta = get_angle(vertices[P], vertices[R0], vertices[Q])
    angle_alpha = get_angle(vertices[P], vertices[R1], vertices[Q]) 

    #print(angle_beta)
    #print(get_angle(vertices[R0],vertices[P],vertices[Q]))
    #print(get_angle(vertices[P],vertices[Q],vertices[R0]))
    #print(angle_alpha)

    #Ahora sumamos los angulos contangentes
    cot_sum = 1/np.tan(angle_beta) + 1/np.tan(angle_alpha)


    return cot_sum


def laplace_beltrami_matrix(mesh):

    vertices =np.array(mesh.vertex_matrix())
    triangles = np.array(mesh.face_matrix())

    W = np.zeros((len(vertices),len(vertices)))
    A = np.zeros((len(vertices),len(vertices)))
    D = np.zeros((len(vertices),len(vertices)))
    
    for v in range(len(vertices)):
        local_triangles = np.where(triangles == v)[0]
        #print(local_triangles)

        #print(v)
        #print("iter:",v, "of ", len(vertices))

        v_triangles = np.zeros((len(local_triangles),3))
        iter=0
        for j in local_triangles:
            v_triangles[iter] = triangles[j]
            iter+=1

        #print(v_triangles)
        #np.array()
        sum_v=0
        area_v=0

        sum_w=0
        for j in local_triangles:
            triangle = triangles[j]

            #Acomodamos v en la primera posición (P)
            #Aqui lo que hacemos es suponer que los triangulos
            #estan ordenadas de conter-clock wise o clock wise
            #con estos if's mantenemos el orden
            if(triangle[0]==v):
                P=v
                Q=triangle[1]
                R=triangle[2]
            if(triangle[1]==v):
                P=v
                Q=triangle[2]
                R=triangle[0]
            if(triangle[2]==v):
                P=v
                Q=triangle[0]
                R=triangle[1]

            #Obtenemos los triangulos alrededor de Q
            local_triangles_Q = np.where(triangles == Q)[0]

            #print("P:",P, " ",local_triangles)
            #print("Q:",Q," ",local_triangles_Q)

            #Obtenemos los triangulos comunes de Q
            comon_triangles = np.intersect1d(local_triangles, local_triangles_Q)
            #comon_triangles = local_triangles_Q

            #print(comon_triangles)

            cot_angles = get_cot_angle(mesh,comon_triangles,P,Q)
            #print(cot_angles)

            area_v += mixed_Voronoi_triangle(vertices[P],vertices[Q],vertices[R])
        
            W[P,Q] = cot_angles/2
            sum_w += cot_angles/2
            

        A[v,v]=sum_w
        D[v,v]=area_v


    C = W - A
    L = np.matmul(np.linalg.inv(D),C)


    return L


def mean_curvature_flow(mesh,dt,N):

    
    vertices = np.array(mesh.vertex_matrix())

    #LM0
    Laplacian = laplace_beltrami_matrix(mesh)
    Laplacian = np.matmul(Laplacian, vertices)

    #print(Laplacian)

    #print("Laplaciano terminado")


    #Inicializacion
    curvature_vertices = copy.deepcopy(vertices)
    
    for t in range(N):
        print(t)
        for i in range(len(vertices)):
            #print("iter:",i, "of ", len(vertices))
        
            #Actualizacion
            new_vertice = curvature_vertices[i] + dt * Laplacian[i] 
            curvature_vertices[i]= new_vertice 

        
        mp = ml.Mesh(vertex_matrix=curvature_vertices,
             face_matrix=m.face_matrix())
        #LMt
        Laplacian = laplace_beltrami_matrix(mp)
        Laplacian = np.matmul(Laplacian, curvature_vertices)

    return curvature_vertices

def mean_curvature(mesh):

    vertices = np.array(mesh.vertex_matrix())
    triangles = np.array(mesh.face_matrix())
    normals = np.array(mesh.vertex_normal_matrix())

    #print(normals)

    Laplacian = laplace_beltrami_matrix(mesh)
    Laplacian = np.matmul(Laplacian, vertices)

    mean_curvatures = np.zeros(len(vertices))

    for v in range(len(vertices)):
        x = - Laplacian[v][0] / (2 *normals[v][0])
        y = - Laplacian[v][1] / (2 *normals[v][1])
        z = - Laplacian[v][2] / (2 *normals[v][2])
        mean_curvatures[v] = (x + y + z)/3

    return mean_curvatures


def colorize(T):
    min_T = np.min(T)
    max_T = np.max(T)

    colors_T = np.ones((len(T),4))

    print("min:",min_T)
    print("max:",max_T)

    for i in range(len(T)):
        if(T[i]<=0):
            colors_T[i,0]=(-70-10*T[i])/-70
            colors_T[i,1]=(-70-10*T[i])/-70
        else:
            colors_T[i,1]=(70-10*T[i])/70
            colors_T[i,2]=(70-10*T[i])/70
    
    return np.clip(colors_T,0,1)


ms = ml.MeshSet()
ms.load_new_mesh('mesh.obj')
m = ms.current_mesh()

curvature_vertices = mean_curvature_flow(m, 0.00001, 50) 

#m = ms.current_mesh()
m2 = ml.Mesh(vertex_matrix=curvature_vertices,
             face_matrix=m.face_matrix())

ms.add_mesh(m2)
ms.save_current_mesh('mesh_smoothed.obj')


mean_curvature_mesh = mean_curvature(m)
mean_curvature_mesh_color = colorize(mean_curvature_mesh)

#m = ms.current_mesh()
m3 = ml.Mesh(vertex_matrix=m.vertex_matrix(),
             face_matrix=m.face_matrix(),
             v_color_matrix=mean_curvature_mesh_color)

ms.add_mesh(m3)
ms.save_current_mesh('mesh_mean_curvature.obj')


mean_curvature_mesh_smoothed = mean_curvature(m2)
mean_curvature_mesh_smoothed_color =colorize(mean_curvature_mesh_smoothed)

#m = ms.current_mesh()
m4 = ml.Mesh(vertex_matrix=curvature_vertices,
             face_matrix=m.face_matrix(),
             v_color_matrix=mean_curvature_mesh_smoothed_color)


ms.add_mesh(m4)
ms.save_current_mesh('mesh_smoothed_mean_curvature.obj')
