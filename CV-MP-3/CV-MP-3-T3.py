import pymeshlab as ml
import numpy as np
import scipy as sp


#Vision 2
#Tarea 3 Ej3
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



def frequency_transfer(m1,m2,K):

    #Obtenemos los Laplacianos de las dos mallas
    L1=laplace_beltrami_matrix(m1)
    L2=laplace_beltrami_matrix(m2)

    #Obtenemos los operadores simetricos
    H1 = - 1/2 * (L1 + np.transpose(L1))
    H2 = - 1/2 * (L2 + np.transpose(L2))

    #Obtenemos eigen valores y eigen vectores de H
    l1,phi1 = np.linalg.eigh(H1)
    l2,phi2 = np.linalg.eigh(H2)

    #Trasponemos los eigen vectores
    phi1 = phi1.T
    phi2 = phi2.T

    #print(l1)
    #print(phi1)
    #print(l2)
    #print(phi2)
    #print(len(phi1))
    #print(len(phi2))

    vertices1 = np.array(m1.vertex_matrix())
    vertices2 = np.array(m2.vertex_matrix())
        
    #Hacemos el cambio de base
    alpha1 = np.matmul(phi1,vertices1)
    alpha2 = np.matmul(phi2,vertices2)
        
    vertex_basis = np.zeros((len(vertices2),3))

    #Componemos la nueva malla 
    for j in range(len(vertices2)):

        for i in range(len(phi2)):
            
            if(i<K):
                #K primeros componentes de malla 1
                vertex_basis[j]+=alpha1[i] * phi2[i][j]
            else:
                #Resto de componentes de malla 2
                vertex_basis[j]+=alpha2[i] * phi2[i][j]

 
    return vertex_basis



ms = ml.MeshSet()
ms.load_new_mesh('sphere.obj')
m1 = ms.current_mesh()

ms.load_new_mesh('torus.obj')
m2 = ms.current_mesh()

vertex_basis= frequency_transfer(m1,m2,3)

#print(m2.vertex_matrix())
#print(vertex_basis)

m3 = ml.Mesh(vertex_matrix=vertex_basis,
            face_matrix=m2.face_matrix())

ms.add_mesh(m3)
ms.save_current_mesh('hybrid_mesh.obj')
