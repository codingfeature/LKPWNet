import cv2
import torch.nn as nn
import torch
class edgeextractor(nn.Module):
    def __init__(self):
        super(edgeextractor,self).__init__()
    def canny(self,img):
        image = img.astype('uint8')
        edge=cv2.Canny(image,threshold1=100,threshold2=200)
        return edge
    def forward(self,x):
        b,c,h,w=x.size()
        edge_features = torch.zeros(b,c,h,w)
        imgs=[]
        edges = []
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                img=x[i,j,:,:]
                imgs.append(img)
        for i in imgs:
            i=i.detach().cpu().numpy()
            edge = self.canny(i)
            edges.append(edge)
        k=0
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                edge_features[i,j,:, :] = torch.from_numpy(edges[k])
                k=k+1
        return edge_features
