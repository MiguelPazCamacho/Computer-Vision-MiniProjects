import pymeshlab as ml
import numpy as np
import copy

#Vision 2
#Tarea 3 Ej1
#Miguel Angel Paz Camacho

def K_neighbors(mesh,vi,K):

    triangles= np.array(mesh.face_matrix())
    #print(triangles)

    #Haremos una lista de conjuntos cada append es un nivel del ring
    K_neighbors_set = []
    K_neighbors_set.append(set())

    #print(vi)
    #Agregamos vi inicial al conjunto
    K_neighbors_set[0].add(vi)

    #Iteramos K veces para encontrar los K siguientes vecinos
    for k in range(K):
        K_neighbors_set.append(set())
        for v in K_neighbors_set[k]:
            #Funcion para localizar v en todos los triangulos
            local_triangles = np.where(triangles == v)[0]
            #print(local_triangles)
            #Extraemos los vertices y los guardamos en el conjunto
            for T in local_triangles:
                t=triangles[T]
                #print(t)
                K_neighbors_set[k+1].add(t[0])
                K_neighbors_set[k+1].add(t[1])
                K_neighbors_set[k+1].add(t[2])
            #print(K_neighbors_set)

    Final_set=set()
    for k in range(K+1):
        Final_set = Final_set.union(K_neighbors_set[k])

    #print("Final set:",Final_set)
    #Convertimos el conjunto en np array 1D
    K_neighbors_array = np.array(list(Final_set))


    return K_neighbors_array



def normalized_weights(mesh, vi, K, sg):

    #Obtenemos los K ring alrededor de vi
    N_K=[]
    for k in range(K+1):
        N_K.append(K_neighbors(mesh,vi,k))

    #print("N_K",N_K[0])
    #print(N_K[1])
    #print(N_K[2])

    K_ring = copy.deepcopy(N_K[K])

    #print("NKK",N_K[0])
    Border_K=[]
    for k in range(K):
        Border_K.append(set(N_K[k+1])- set(N_K[k]))

    w_array = np.zeros(len(K_ring))


    #print(Border_K[0])
    #print(Border_K[1])

    iter=0
    w_array[0]=0 #w(vi)=0 
    iter+=1
    K_ring_sum=0
    for k in range(K):
        #print(Border_K[k])
        #print(len(Border_K[k]))
        for j in range(len(Border_K[k])):
            #print(j)
            w_array[iter] = np.exp( -((k+1)**2) /(2*sg**2))
            K_ring_sum+=w_array[iter]
            iter+=1

    #print(w_array)

    #Ahora normalizmos
    w_norm_array = np.zeros(len(K_ring))

    for j in range(len(w_array)):
        w_norm_array[j]= w_array[j]/K_ring_sum
    

    return w_norm_array


def gaussian_convolution(mesh,vi,f,K,sg):


    #vertices = np.array(mesh.vertex_matrix())

    #N_K = K_neighbors(mesh,vi,K)

    #Obtenemos los K ring alrededor de vi
    N_K=[]
    for k in range(K+1):
        N_K.append(K_neighbors(mesh,vi,k))

    #print("N_K",N_K[0])
    #print(N_K[1])
    #print(N_K[2])

    K_ring = copy.deepcopy(N_K[K])

    #print("NKK",N_K[0])
    Border_K=[]
    for k in range(K):
        Border_K.append(set(N_K[k+1])- set(N_K[k]))

    #print(Border_K[0])
    #print(Border_K[1])

    w_n = normalized_weights(mesh,vi,K,sg)

    #print(N_K)
    #print(len(N_K))
    #print(w_n)
    #print(len(w_n))

    mu=0
    iter=1
    for k in range(K):
        for j in Border_K[k]:
            #print(j)
            #print(w_n[iter])
            #print(f[j])
            mu+= w_n[iter]*f[j]
            iter+=1

    return mu


def unsharp_masking_mesh(mesh,K,sg, beta):

    vertices = np.array(mesh.vertex_matrix())

    x_enhanced = np.zeros((len(vertices),3))

    
    valores_x = [fila[0] for fila in vertices]
    valores_x = np.array(valores_x)
    valores_y = [fila[1] for fila in vertices]
    valores_y = np.array(valores_y)
    valores_z = [fila[2] for fila in vertices]
    valores_z = np.array(valores_z)
    
    iter=0
    for v in vertices:
        print("iter:",iter, "of ", len(vertices))
        mu=gaussian_convolution(mesh,iter,valores_x,K,sg)
        x_enhanced[iter,0] = v[0] + beta * (v[0] - mu) 
        mu=gaussian_convolution(mesh,iter,valores_y,K,sg)
        x_enhanced[iter,1] = v[1] + beta * (v[1] - mu)
        mu=gaussian_convolution(mesh,iter,valores_z,K,sg)
        x_enhanced[iter,2] = v[2] + beta * (v[2] - mu) 
        iter+=1
        


    return x_enhanced



ms = ml.MeshSet()
ms.load_new_mesh('mesh.obj')
m = ms.current_mesh()

x_enhanced = unsharp_masking_mesh(m,2,1,1)

m = ms.current_mesh()
m2 = ml.Mesh(vertex_matrix=x_enhanced,
             face_matrix=m.face_matrix())

ms.add_mesh(m2)
ms.save_current_mesh('mesh_enhanced.obj')

