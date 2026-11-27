import numpy as np
from matplotlib import pyplot as plt
import cv2

def range_projection(current_vertex, fov_up=3.0, fov_down=-24.8, proj_H=64, proj_W=900, max_range=80):
  """ Project a pointcloud into a spherical projection, range image.
      Args:
        current_vertex: raw point clouds
      Returns: 
        proj_range: projected range image with depth, each pixel contains the corresponding depth
        proj_vertex: each pixel contains the corresponding point (x, y, z, 1)
        proj_intensity: each pixel contains the corresponding intensity
        proj_idx: each pixel contains the corresponding index of the point in the raw point cloud
  """
  # laser parameters
  fov_up = fov_up / 180.0 * np.pi  # field of view up in radians
  fov_down = fov_down / 180.0 * np.pi  # field of view down in radians
  fov = abs(fov_down) + abs(fov_up)  # get field of view total in radians
  
  # get depth of all points
  depth = np.linalg.norm(current_vertex[:, :3], 2, axis=1)
  current_vertex = current_vertex[(depth > 0) & (depth < max_range)]  # get rid of [0, 0, 0] points
  depth = depth[(depth > 0) & (depth < max_range)]
  
  # get scan components
  scan_x = current_vertex[:, 0]
  scan_y = current_vertex[:, 1]
  scan_z = current_vertex[:, 2]
  intensity = current_vertex[:, 3]
  
  # get angles of all points
  yaw = np.arctan2(scan_y, scan_x)
  pitch = np.arcsin(scan_z / depth)
  
  # get projections in image coords
  proj_x = 0.5 * (yaw / np.pi + 1.0)  # in [0.0, 1.0]
  proj_y = 1.0 - (pitch + abs(fov_down)) / fov  # in [0.0, 1.0]
  
  # scale to image size using angular resolution
  proj_x *= proj_W  # in [0.0, W]
  proj_y *= proj_H  # in [0.0, H]
  
  # round and clamp for use as index
  proj_x = np.floor(proj_x)
  proj_x = np.minimum(proj_W - 1, proj_x)
  proj_x = np.maximum(0, proj_x).astype(np.int32)  # in [0,W-1]
  
  proj_y = np.floor(proj_y)
  proj_y = np.minimum(proj_H - 1, proj_y)
  proj_y = np.maximum(0, proj_y).astype(np.int32)  # in [0,H-1]
  
  # order in decreasing depth
  order = np.argsort(depth)[::-1]
  depth = depth[order]
  intensity = intensity[order]
  proj_y = proj_y[order]
  proj_x = proj_x[order]

  scan_x = scan_x[order]
  scan_y = scan_y[order]
  scan_z = scan_z[order]
  
  indices = np.arange(depth.shape[0])
  indices = indices[order]
  
  proj_range = np.full((proj_H, proj_W), -1,
                       dtype=np.float32)  # [H,W] range (-1 is no data)
  proj_vertex = np.full((proj_H, proj_W, 4), -1,
                        dtype=np.float32)  # [H,W] index (-1 is no data)
  proj_idx = np.full((proj_H, proj_W), -1,
                     dtype=np.int32)  # [H,W] index (-1 is no data)
  proj_intensity = np.full((proj_H, proj_W), -1,
                     dtype=np.float32)  # [H,W] index (-1 is no data)
  
  proj_range[proj_y, proj_x] = depth
  proj_vertex[proj_y, proj_x] = np.array([scan_x, scan_y, scan_z, np.ones(len(scan_x))]).T
  proj_idx[proj_y, proj_x] = indices
  proj_intensity[proj_y, proj_x] = intensity
  
  return proj_range, proj_vertex, proj_intensity, proj_idx


def applyTransformation(points, tranformation):

    assert tranformation.shape[0] == 4
    assert tranformation.shape[1] == 4
    if len(points.shape) == 2:
        assert points.shape[0] == 3
        organizedPtCld = False
    elif len(points.shape) == 3:
        assert points.shape[-1] == 3
        organizedPtCld = True
    else:
        exit(-1)
    
    if organizedPtCld:
        initalShape = points.shape
        points = points.reshape([-1,initalShape[-1]]).T
        
    points = np.dot(tranformation[:3,:3], points)

    for i in range(3):
        points[i,:] = points[i,:] + tranformation [i,3]

    if organizedPtCld:
        points = points.T.reshape(initalShape)
    
    return points

def projectPointCldonImage(points, tform, images, P):
    assert P.shape[0] == 3
    assert P.shape[1] == 4

    assert tform.shape[0] == 4
    assert tform.shape[1] == 4

    assert points.shape[-1] == 3

    #images = cv2.cvtColor(images,cv2.COLOR_BGR2RGB)

    # Apply transform
    points = applyTransformation(points, tform)

    points = points.reshape([-1,3])
    depth = points[:,2]
    points = np.concatenate((points,np.ones((points.shape[0],1))),axis=1)

    projPts = np.dot(P,points.transpose()).transpose() 
    points2D = projPts/projPts[:,2:3].repeat(3, 0).reshape(projPts.shape[0],3) 

    mask = np.ones(depth.shape[0], dtype=bool)
    mask = np.logical_and(mask, depth > 2)
    mask = np.logical_and(mask, depth < 70)
    mask = np.logical_and(mask, points2D[:,0] > 1)
    mask = np.logical_and(mask, points2D[:,0] < images.shape[0] - 1)
    mask = np.logical_and(mask, points2D[:,1] > 1)
    mask = np.logical_and(mask, points2D[:,1] < images.shape[1] - 1)

    points2D = points2D[mask,:]
    depth = depth[mask]
    color = depth - min(depth)
    color = (color/max(color))*255
    color = np.expand_dims(color,1)

    # Plot using matplot
    fig, ax = plt.subplots(1,1,figsize=(9, 16))
    ax.imshow(images)
    ax.scatter(points2D[:,0],points2D[:,0], c=color, cmap='gist_rainbow', s=0.1)
    ax.axis('off')

    plt.savefig("test.png", bbox_inches='tight', pad_inches=0, dpi=300)

    plt.close(fig)



def getPointMask(points, depth, rows, cols, minDist, maxDist):
    
    mask = np.ones(depth.shape[0], dtype=bool)
    mask = np.logical_and(mask, depth > minDist)
    mask = np.logical_and(mask, depth < maxDist)
    mask = np.logical_and(mask, points[0,:] > 1)
    mask = np.logical_and(mask, points[0,:] < cols - 1)
    mask = np.logical_and(mask, points[1,:] > 1)
    mask = np.logical_and(mask, points[1,:] < rows - 1)

    return mask 

def projectPointsToCamFrameKITTI(points, P, R):
    assert points.shape[0] == 3
    assert R.shape[0] == 4
    assert R.shape[1] == 4
    assert P.shape[0] == 3
    assert P.shape[1] == 4


    points = np.concatenate((points,np.ones((1,points.shape[1]))))

    T = np.dot(R,points)

    projPoints = np.dot(P,T)

    points = projPoints/projPoints[2:3, :].repeat(3, 0).reshape(3, projPoints.shape[1]) #These points are in camera co-ordinates
    return points

def get2DPointsInCamFrameKITTI(points, rows, cols, P, R):
    assert R.shape[0] == 4
    assert R.shape[1] == 4
    assert P.shape[0] == 3
    assert P.shape[1] == 4
    assert points.shape[0] == 3

    depth = points[2,:]
    
    points =  projectPointsToCamFrameKITTI(points, P, R)

    return points

def get3DPointsInCamFrameKITTI(points, rows, cols, P, R):
    assert R.shape[0] == 4
    assert R.shape[1] == 4
    assert P.shape[0] == 3
    assert P.shape[1] == 4
    # assert points.shape[0] == 3

    points2D = projectPointsToCamFrameKITTI(points[:3,:], P, R)

    mask = getPointMask(points2D, points[2,:], rows, cols, 1, 80)

    points3D = points[:,mask]

    return points3D

def renderLiDARImageOverLap(points, image, transformation, P, R, filename):
    assert R.shape[0] == 4
    assert R.shape[1] == 4
    assert P.shape[0] == 3
    assert P.shape[1] == 4
    assert points.shape[0] == 3

    
    points = applyTransformation(points, transformation)
    depth = points[2,:]
    
    points = get2DPointsInCamFrameKITTI(points,image.shape[0], image.shape[0], P, R)

    # Remove points that are not in the field of view
    mask = getPointMask(points, depth, image.shape[0], image.shape[1], 1, 80)
    
    

    points = points[:, mask]
    depth = depth[mask]
    color = depth - min(depth)
    color = (color/max(color))*255
    color = np.expand_dims(color,1)
  
   

    # Plot using matplot
    fig, ax = plt.subplots(1,1,figsize=(9, 16))
    ax.imshow(image)
    ax.scatter(points[0,:],points[1,:], c=color, cmap='gist_rainbow', s=0.1)
    ax.axis('off')

    plt.savefig(filename, bbox_inches='tight', pad_inches=0, dpi=300)

    plt.close(fig)





