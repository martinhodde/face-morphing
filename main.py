import correspondence
import morph
import modeling

if __name__ == "__main__":
    """
    Run all code from project 3, writing all output images to the 'out/' directory.
    """

    """ Uncomment below to perform point selection manually """
    # correspondence.write_points('data/martin.jpg')
    # correspondence.write_points('data/joker.jpg')
    # correspondence.write_points('data/martin2.jpg')

    # morphing
    morph.morph_images('data/martin.jpg', 'data/joker.jpg', None, False, False, True, True)
    morph.morph_images('data/martin.jpg', 'data/joker.jpg', None, False, False, False, False)

    # mean face
    modeling.model_collection('danes', True)

    # warp between self and mean face
    morph.morph_images('data/martin2.jpg', 'data/danes_mean_face.jpg', None, True, False, False, False)
    morph.morph_images('data/danes_mean_face.jpg', 'data/martin2.jpg', None, True, False, False, False)

    # caricatures
    morph.morph_images('data/martin2.jpg', 'data/danes_mean_face.jpg', -1.0, True, False, False, False)
    morph.morph_images('data/martin2.jpg', 'data/danes_mean_face.jpg', -0.5, True, False, False, False)
    morph.morph_images('data/martin2.jpg', 'data/danes_mean_face.jpg', 1.5, True, False, False, False)
    morph.morph_images('data/martin2.jpg', 'data/danes_mean_face.jpg', 2.0, True, False, False, False)

    # gender change
    modeling.model_collection('danes_women', False)
    morph.morph_images('data/martin2.jpg', 'data/danes_women_mean_face.jpg', None, False, True, False, False)
