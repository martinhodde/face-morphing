import glob
import numpy as np
import skimage as sk
import skimage.io as skio

if __name__ == "__main__":
    pt_files = glob.glob('danes/*.txt')
    for pt_file in pt_files:
        with open(pt_file) as file:
            pts = []
            im = sk.img_as_float(skio.imread(pt_file[:-3] + 'bmp'))
            for line in file.readlines()[16:74]:
                split_line = line.split()
                pt = (np.rint(float(split_line[3]) * im.shape[0]), np.rint(float(split_line[2]) * im.shape[1]))
                pts.append(pt)
            np.savetxt(pt_file, pts)
