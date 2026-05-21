import numpy as np 
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

x  = np.array([[1,2,1],
       [3,5,4],
       [4,7,6]])

#Averaging the columns 
def centered(x):
    x1=np.mean(x[:,0])
    x2=np.mean(x[:,1])
    x3=np.mean(x[:,2])
    
    avg_x = x- np.array([[x1,x2,x3],
                        [x1,x2,x3],
                        [x1,x2,x3]])
    return avg_x

B=centered(x)
Bt=np.transpose(B) #transpose of B

BtB= Bt@B #matrix multiplication

evl, evs= np.linalg.eig(BtB)

V_corrected = evs / np.sqrt(evl)


# v1= (1/(evl[0])**0.5)*evs[:,0]
# v2= (1/(evl[1])**0.5)*evs[:,1]
# v3= (1/(evl[2])**0.5)*evs[:,2]

# V=np.array([v1,v2,v3])
Vx= x @ V_corrected

# print( "eigenvalues ", evl)
V = Vx[:, :2]  # replace with your actual V




print("eigenvectors :", evs)
print(V)
# print(B)
# print(Bt)