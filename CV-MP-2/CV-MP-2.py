import pymeshlab as ml
import numpy as np

#Vision 2
#Miguel Angel Paz Camacho

#Funcion para obtener el area del triangulo
def triangle_area(P,Q,R):
    A=Q-P
    B=R-P
    AB=np.cross(A,B)
    return np.linalg.norm(AB)/2

#Funcion para obter el angulo formado por los segmentos AB,CB
# para obtener el angulo del punto B
def get_angle(A,B,C):
    AB= A-B
    CB= C-B
    return np.arccos(np.dot(AB,CB)/(np.linalg.norm(AB)*np.linalg.norm(CB)))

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
            

#Funcion que calcula el area de todos los puntos de la malla
def areas_local_mixed_Voronoi_cell(mesh_file):
    #Cargando Modelo
    ms = ml.MeshSet()
    ms.load_new_mesh(mesh_file)

    m= ms.current_mesh()

    vertices=np.array(m.vertex_matrix())
    triangles=np.array(m.face_matrix())
    
    num_vertices = len(vertices)
    mixed_voronoi_areas = np.zeros(num_vertices)  

    for T in triangles:
        #Para cada vertice del triangulo calculamos su area
        mixed_voronoi_areas[T[0]] += mixed_Voronoi_triangle(vertices[T[0]],vertices[T[1]],vertices[T[2]])

        mixed_voronoi_areas[T[1]] += mixed_Voronoi_triangle(vertices[T[1]],vertices[T[0]],vertices[T[2]])

        mixed_voronoi_areas[T[2]] += mixed_Voronoi_triangle(vertices[T[2]],vertices[T[0]],vertices[T[1]]) 

    return mixed_voronoi_areas


def gaussian_triangle(P,Q,R):
    #Regresamos el mixed voronoi area y el angulo que forma el punto P
    return mixed_Voronoi_triangle(P,Q,R), get_angle(R,P,Q)

def gaussian_curvature(mesh_file):
    #Cargando Modelo
    ms = ml.MeshSet()
    ms.load_new_mesh(mesh_file)

    m= ms.current_mesh()

    vertices=np.array(m.vertex_matrix())
    triangles=np.array(m.face_matrix())
    
    num_vertices = len(vertices)
    gaussian_curvatures = np.zeros(num_vertices)
    

    for i in range(num_vertices):
        #Encontramos los triangulos que tienen el indice i
        local_triangles = np.where(triangles == i)[0] 
          
        total_angle_sum = 0
        area_sum = 0

        for j in local_triangles:
            triangle = triangles[j]

            if(triangle[0]==i):
                P=i
                Q=triangle[1]
                R=triangle[2]
            if(triangle[1]==i):
                P=i
                Q=triangle[0]
                R=triangle[2]
            if(triangle[2]==i):
                P=i
                Q=triangle[1]
                R=triangle[0]
        
            triangle_area , angle = gaussian_triangle(vertices[P],vertices[Q],vertices[R])
            area_sum+= triangle_area
            total_angle_sum+= angle
    

        # Calculate the Gaussian curvature using the formula
        gaussian_curvatures[i] = (2 * np.pi - total_angle_sum) / area_sum

    return gaussian_curvatures



def colorize(T):

    min_T=np.min(T)
    max_T=np.max(T)

    colors_T=np.zeros((len(T),4))

    for i in range(len(T)):
        if(T[i]<min_T/500):
            colors_T[i] = [0,0,1,1]
        if(T[i]==0):
            colors_T[i] = [1,1,1,1]
        if(T[i]>max_T/500):
            colors_T[i] = [1,0,0,1]
        if(min_T/500<=T[i] and T[i]<=max_T/500):
            if(T[i]<0):
                a = min_T/500 #0
                b = 0 #1
                colors_T[i] = [ -(T[i]/a)+1, -(T[i]/a)+1, 1, 1]
            if(T[i]>0):
                a = 0 #1
                b = max_T/500 #0
                colors_T[i] = [1, -(T[i]/b-1), -(T[i]/b-1), 1]


    return colors_T


def clasificator(mesh):
    #Cargando Modelo
    ms = ml.MeshSet()
    ms.load_new_mesh(mesh)

    m= ms.current_mesh()

    vertices=len(m.vertex_matrix())
    triangles=len(m.face_matrix())
    aristas = len(m.face_matrix())*3/2

    #Regresamos el numero de agujeros de acuerdo
    #a la caracteristica de Euler
    return int(1 - (vertices - aristas + triangles)/2)

import os    
def object_clasificator(Carpeta):
    archivos = os.listdir(Carpeta)
    
    holes_counter=np.zeros(len(archivos))
    holes_file=np.zeros((len(archivos),len(archivos)))

    for archivo in archivos:
        #print(archivo[:-4])
        agujeros=clasificator(Carpeta+'\\'+archivo)

        holes_file[agujeros][int(holes_counter[agujeros])]=int(archivo[:-4])
        holes_counter[agujeros]+=1
        
    return holes_counter, holes_file



print("Tarea 2")



#Ejercicio 1
V_Areas=areas_local_mixed_Voronoi_cell('face.obj')
print(V_Areas)

#Ejercicio 2
V_K=gaussian_curvature('face.obj')
print(V_K)

#Creamos el mesh con colores
Color_Mesh=colorize(V_K)

ms = ml.MeshSet()
ms.load_new_mesh('face.obj')

m= ms.current_mesh()
m2=ml.Mesh(vertex_matrix=m.vertex_matrix(),
           face_matrix=m.face_matrix(),
           v_color_matrix=Color_Mesh)

#Guardamos el mesh
ms.add_mesh(m2)
ms.save_current_mesh('gaussian_curvature_face.obj')

#Ejercicio 3
holes_counter, holes_file = object_clasificator('seats')
for i in range(len(holes_counter)):
    if(holes_counter[i]!=0):
        print("Numero de agujeros ", i, " total: ", holes_counter[i], " . Figuras: ",end=" ")
        for k in range(int(holes_counter[i])):
            print(holes_file[i][k]," ,",end=" ")
        print()
#print(holes_counter)
#print(holes_file)
