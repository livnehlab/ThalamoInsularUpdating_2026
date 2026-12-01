"""Choose by hand which part of a behaviour video facemap should look at.

Two regions are picked per video, in an OpenCV window: first the crop, which
throws away everything around the mouse, and then the ROI inside that crop,
which is the patch whose motion facemap decomposes. This is the only step of the
pipeline that needs someone at the screen, so every video is picked first and
run_facemap.py processes them all afterwards.
"""
import cv2

# The frame is shown at half size, so a full resolution video fits on the screen
RESIZE_FACTOR = 0.5

# Frames are cropped in batches rather than one at a time, which is significantly
# faster than writing each frame as it is read
BUFFER_SIZE = 800

# Only the motion of one patch is decomposed, so one ROI is picked per video
NUM_ROIS = 1


def crop_video(video_path, output_path, roi):
    """Write a copy of the video holding only the cropped region."""
    x, y, w, h = roi

    cap = cv2.VideoCapture(video_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, cap.get(cv2.CAP_PROP_FPS), (w, h))

    ret = True
    while ret:
        buffer = []
        while len(buffer) < BUFFER_SIZE:
            ret, frame = cap.read()
            if not ret:
                break
            buffer.append(frame)

        for buffered_frame in buffer:
            out.write(buffered_frame[y:y + h, x:x + w])

    cap.release()
    out.release()


def select_crop_region(video_path):
    """Pick the crop of a video by hand, off its first frame.

    Returned as the x and y the crop starts at and its width and height, in the
    coordinates of the full frame rather than of the resized one shown.
    """
    cap = cv2.VideoCapture(video_path)
    _, first_frame = cap.read()
    cap.release()

    resized_frame = cv2.resize(first_frame, None, fx=RESIZE_FACTOR, fy=RESIZE_FACTOR)
    coordinates = cv2.selectROI('Select ROI', resized_frame, False, False)
    cv2.destroyAllWindows()

    return tuple(int(coordinate / RESIZE_FACTOR) for coordinate in coordinates)


def select_rois_from_cropped(video_path, crop_coords, num_rois=NUM_ROIS):
    """Pick the ROIs facemap decomposes, off the cropped first frame.

    Each one is returned as the x and y it starts and ends at, in the
    coordinates of the cropped frame, which is what facemap is given.
    """
    crop_x, crop_y, crop_width, crop_height = crop_coords

    cap = cv2.VideoCapture(video_path)
    _, frame = cap.read()
    cap.release()

    cropped_frame = frame[crop_y:crop_y + crop_height, crop_x:crop_x + crop_width]

    rois_coords = []
    for i in range(num_rois):
        x, y, w, h = cv2.selectROI(
            f'Select ROI {i + 1}/{num_rois} - Cropped View', cropped_frame, fromCenter=False, showCrosshair=True)
        rois_coords.append((int(x), int(x + w), int(y), int(y + h)))

    cv2.destroyAllWindows()
    return rois_coords


def find_coordinates(video_path):
    """The crop and the ROIs of one video, both picked by hand."""
    crop_coords = select_crop_region(video_path)
    rois_coords = select_rois_from_cropped(video_path, crop_coords)
    return crop_coords, rois_coords
