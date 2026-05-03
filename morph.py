import argparse

import skimage as sk
import skimage.io as skio
import numpy as np
import matplotlib.pyplot as plt
import imageio

from scipy.spatial import Delaunay
from scipy.interpolate import RectBivariateSpline
from skimage.draw import polygon

def morph_images(imname1, imname2, alpha, warp, gender, triangles, midway):
    """
    Morph images together, displaying triangulation and midway image as necessary.
    """

    # read in the images and convert to double
    im1, im2 = sk.img_as_float(skio.imread(imname1)), sk.img_as_float(skio.imread(imname2))

    # load point correspondences for input images
    pname1 = 'coordinates/{}_coordinates.txt'.format(imname1[5:-4])
    pname2 = 'coordinates/{}_coordinates.txt'.format(imname2[5:-4])
    im1_pts, im2_pts = np.loadtxt(pname1), np.loadtxt(pname2)

    # compute triangulation from the average of the two point sets
    tri = triangulation(im1_pts, im2_pts)

    # compute interpolation functions for each color channel for each image
    interp1, interp2 = interp_function(im1), interp_function(im2)

    # save the point triangulation images
    if triangles:
        save_triangles(im1, im1_pts, tri, imname1[5:-4])
        save_triangles(im2, im2_pts, tri, imname2[5:-4])

    # compute the mid-way image
    if midway:
        mid_img = midway_image(im1.shape, im1_pts, im2_pts, interp1, interp2, tri)
        skio.imsave('out/{}_{}_midway.jpg'.format(imname1[5:-4], imname2[5:-4]), sk.img_as_ubyte(np.clip(mid_img, 0, 1)))

    if gender:
        # change shape
        face_shape = caricature(im1.shape, im1_pts, 0.25 * im1_pts + 0.75 * im2_pts, interp1, tri, 1)
        skio.imsave('out/{}_{}_shape_change.jpg'.format(imname1[5:-4], imname2[5:-4]), sk.img_as_ubyte(np.clip(face_shape, 0, 1)))

        # change color
        face_color = 0.25 * im1 + 0.75 * caricature(im2.shape, im2_pts, im1_pts, interp2, tri, 1)
        skio.imsave('out/{}_{}_color_change.jpg'.format(imname1[5:-4], imname2[5:-4]), sk.img_as_ubyte(np.clip(face_color, 0, 1)))

        # change both shape and color
        face_full = morph(im1.shape, im1_pts, im2_pts, tri, interp1, interp2, 0.75)
        skio.imsave('out/{}_{}_shape_color_change.jpg'.format(imname1[5:-4], imname2[5:-4]), sk.img_as_ubyte(np.clip(face_full, 0, 1)))
    elif warp:
        # warp first image onto second image, subject to alpha
        if not alpha:
            alpha = 1.0
        face = caricature(im1.shape, im1_pts, im2_pts, interp1, tri, alpha)
        skio.imsave('out/{}_{}_warp_{}.jpg'.format(imname1[5:-4], imname2[5:-4], alpha), sk.img_as_ubyte(np.clip(face, 0, 1)))
    else:
        # save gif of full morph sequence
        sequence = morph_seq(im1.shape, im1_pts, im2_pts, interp1, interp2, tri, 45)
        imageio.mimsave('out/{}_{}_morph.gif'.format(imname1[5:-4], imname2[5:-4]),
                        [sk.img_as_ubyte(np.clip(f, 0, 1)) for f in sequence], fps=30)

def morph_seq(im_shape, im1_pts, im2_pts, interp1, interp2, tri, num_frames):
    """
    Create an animated sequence of morphed frames from first image to second image.
    """

    return [morph(im_shape, im1_pts, im2_pts, tri, interp1, interp2, frac) for frac in np.linspace(0, 1, num_frames)]

def caricature(im_shape, im_pts, mean_pts, interp, tri, alpha):
    """
    Produce a caricature of the input image with respect to the provided mean points,
    subject to the given alpha value.
    """

    # define caricature point set
    car_pts = im_pts + alpha * (mean_pts - im_pts)

    # warp input image onto caricature points
    face = np.zeros(im_shape)
    for tri1, tri2 in zip(car_pts[tri], im_pts[tri]):
        face += warp_interp(im_shape, tri1, tri2, interp)

    return face.clip(0, 1)

def midway_image(im_shape, im1_pts, im2_pts, interp1, interp2, tri):
    """
    Compute the midway morphed image between the input images.
    """

    return morph(im_shape, im1_pts, im2_pts, tri, interp1, interp2, 0.5)

def morph(im_shape, im1_pts, im2_pts, tri, interp1, interp2, frac):
    """
    Morph the two images together with given triangulation, fraction, and interpolation functions.
    """

    # get weighted average of points
    inter_pts = (1 - frac) * im1_pts + frac * im2_pts

    # define corresponding triangles
    im1_tris, im2_tris, inter_tris = im1_pts[tri], im2_pts[tri], inter_pts[tri]

    # apply warp to source and target for each intermediate triangle
    im_out = np.zeros(im_shape)
    for tri1, tri2, tri_inter in zip(im1_tris, im2_tris, inter_tris):
        src_warp, target_warp = warp_interp(im_shape, tri_inter, tri1, interp1), warp_interp(im_shape, tri_inter, tri2, interp2)

        # interpolate from source and target images
        im_out += (1 - frac) * src_warp + frac * target_warp
        
    return im_out.clip(0, 1)

def warp_interp(im_shape, tri1, tri2, interp):
    """
    Warp the first triangle to the second, then interpolate color with provided function.
    """

    # get polygon mask and apply transformation
    rr, cc = polygon(tri1[:,1], tri1[:,0])
    pts = np.vstack([cc, rr, np.ones(rr.shape)]).astype(int)
    trans_pts = affine_transform(tri1, tri2) @ pts
    
    # interpolate for each color channel
    img_out = np.zeros(im_shape)
    for c in range(im_shape[2]):
        img_out[pts[1], pts[0], c] += interp[c](trans_pts[1], trans_pts[0], grid=False)

    return img_out

def interp_function(im):
    """
    Return a list of interpolation functions for each color channel for the input image.
    """

    return [RectBivariateSpline(np.arange(im.shape[0]), np.arange(im.shape[1]), im[:,:,c]) for c in range(im.shape[2])]

def affine_transform(tri1, tri2):
    """
    Compute the affine transformation matrix between two triangles.
    """

    A, B = np.vstack([tri1.T, [1, 1, 1]]), np.vstack([tri2.T, [1, 1, 1]])
    return B @ np.linalg.inv(A)

def triangulation(pts1, pts2):
    """
    Return the Delaunay triangulation of the average of the input point sets.
    """

    return Delaunay((pts1 + pts2) / 2).simplices

def save_triangles(im, pts, tri, imname):
    """
    Save the triangulated points overlayed on top of the input image.
    """

    plt.imshow(im)
    plt.triplot(pts[:,0], pts[:,1], tri)
    plt.plot(pts[:,0], pts[:,1], 'o')
    plt.savefig('out/{}_points.jpg'.format(imname))
    plt.close('all')

if __name__ == "__main__":
    # parse command-line arguments
    parser = argparse.ArgumentParser(description="Face morphing.")
    parser.add_argument("imname1", type=str, help="First image to morph.")
    parser.add_argument("imname2", type=str, help="Second image to morph.")
    parser.add_argument("alpha", type=float, nargs="?", help="Extrapolation level.")
    parser.add_argument("-w", action="store_true", help="Produce single frame warp rather than a full morph sequence.")
    parser.add_argument("-g", action="store_true", help="Bells and whistles: gender change.")
    parser.add_argument("-t", action="store_true", help="Save point triangulation images.")
    parser.add_argument("-m", action="store_true", help="Compute the mid-way image.")
    args = parser.parse_args()

    morph_images("data/" + args.imname1, "data/" + args.imname2, args.alpha, args.w, args.g, args.t, args.m)
