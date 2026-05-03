import argparse

import skimage as sk
import skimage.io as skio
import numpy as np
import matplotlib.pyplot as plt

def write_points(imname):
    """
    Display the two input images, writing clicked coordinates to text files.
    """

    # read in the image and convert to double
    im = skio.imread(imname)
    im = sk.img_as_float(im)

    # display the image and click points until keyboard interrupt
    plt.imshow(im)
    x_coords, y_coords = [], []
    try:
        while True:
            # get clicked coordinates
            pt = plt.ginput(n=1, timeout=0)
            x_coords.append(pt[0][0])
            y_coords.append(pt[0][1])

            # plot points selected so far
            plt.scatter(x_coords, y_coords, c='red')
            plt.draw()
    except KeyboardInterrupt:
        plt.close('all')
        fname = "coordinates/" + imname[5:-4] + "_coordinates.txt"
        coords = list(zip(x_coords, y_coords))
        np.savetxt(fname, coords)

if __name__ == "__main__":
    # parse command-line arguments
    parser = argparse.ArgumentParser(description="Defining correspondences.")
    parser.add_argument("imname", type=str, help="Image to display for point selection.")
    args = parser.parse_args()

    write_points("data/" + args.imname)
