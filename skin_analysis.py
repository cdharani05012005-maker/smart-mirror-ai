import numpy as np

def analyze_skin(face_gray):
    brightness = np.mean(face_gray)

    if brightness < 90:
        return "Dry Skin - Use Moisturizer"
    elif brightness < 140:
        return "Normal Skin - Maintain Routine"
    else:
        return "Oily Skin - Oil Control Recommended"
