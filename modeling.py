import argparse
import glob

import skimage as sk
import skimage.io as skio
import numpy as np

import morph

def model_collection(dirname, save_inter):
    """
    Model a population based on labeled photo collection.
    """

    # read in images and labeled key points of given population
    pts, imgs = [], []
    for file in glob.glob('{}/*.txt'.format(dirname)):
        pts.append(np.loadtxt(file))
        imgs.append(sk.img_as_float(skio.imread(file[:-3] + 'bmp')))

    # format points by swapping coordinate values
    pts = np.array(list(map(lambda p : np.hstack([p[:,1].reshape(-1, 1), p[:,0].reshape(-1, 1)]), pts)))

    # compute average face and average points
    avg_face, avg_pts = mean_face(imgs, pts, save_inter)

    skio.imsave('out/{}_mean_face.jpg'.format(dirname), sk.img_as_ubyte(np.clip(avg_face, 0, 1)))
    np.savetxt('coordinates/{}_mean_face_coordinates.txt'.format(dirname), avg_pts)

def mean_face(imgs, pts, save_inter):
    """
    Compute the average face of the input population given by the source images
    and selected key points.
    """

    # calculate mean point set and add corners
    m, n = imgs[0].shape[:2]
    corners = [[0, 0], [n-1, 0], [0, m-1], [n-1, m-1]]
    mean_pts = np.vstack([np.mean(pts, axis=0), corners])

    # get triangulation and define corresponding triangles
    tri = morph.triangulation(mean_pts, mean_pts)

    # accumulate faces
    faces = []
    for i, (img, pt) in enumerate(zip(imgs, pts)):
        img_pts = np.vstack([pt, corners])

        # warp and interpolate color at each triangle in given image
        face = np.zeros(img.shape)
        interp = morph.interp_function(img)
        for tri1, tri2 in zip(mean_pts[tri], img_pts[tri]):
            face += morph.warp_interp(img.shape, tri1, tri2, interp)

        face = face.clip(0, 1)
        faces.append(face)

        if save_inter:
            skio.imsave('out/face{}.jpg'.format(i), sk.img_as_ubyte(np.clip(face, 0, 1)))

    return np.mean(faces, axis=0).clip(0, 1), mean_pts

if __name__ == "__main__":
    # parse command-line arguments
    parser = argparse.ArgumentParser(description="Face modeling.")
    parser.add_argument("dirname", type=str, help="Name of directory containing population image data.")
    parser.add_argument("-s", action="store_true", help="Save intermediate warped images.")
    args = parser.parse_args()

    model_collection(args.dirname, args.s)
