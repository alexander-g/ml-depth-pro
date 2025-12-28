import time
import pylab as plt

import torch
from src import depth_pro

# Load model and preprocessing transform
t00 = time.time()
model, transform = depth_pro.create_model_and_transforms()
model.eval().cuda()
t01 = time.time()
print('model loading time:', t01-t00)

# Load and preprocess an image.
#imagefile = 'testdata/PXL_20241015_142423018.jpg'
#imagefile = 'testdata/PXL_20241015_142646462.jpg'
imagefile = 'sheep.jpg'
image, _, f_px = depth_pro.load_rgb(imagefile)
image = transform(image)

# Run inference.
t0 = time.time()
prediction = model.infer(image.cuda(), f_px=f_px)
t1 = time.time()
print('runtime:', t1-t0)

depth = prediction["depth"].cpu().numpy()  # Depth in [m].
print(depth.min(), depth.max())
focallength_px = prediction["focallength_px"]  # Focal length in pixels.
print('f:', focallength_px)

def compute_fov_deg(f_px:torch.Tensor, W:int):
    fov_rad = 2 * torch.atan(0.5 * W / f_px)
    fov_deg = fov_rad * (180 / torch.pi)
    return fov_deg

#print('fov (deg):', compute_fov_deg(torch.tensor(f_px), image.shape[-2]))


depth_normalized = depth - depth.min()
depth_normalized = depth_normalized / depth_normalized.max()
depth_vis = plt.cm.jet( 1.0 - depth_normalized )

plt.imsave('vis.png', depth_vis)


p0_xy = (794,1345)
p1_xy = (901,1797)
print(depth[ p0_xy[1], p0_xy[0] ])
print(depth[ p1_xy[1], p1_xy[0] ])


#distance: 17.78 mm