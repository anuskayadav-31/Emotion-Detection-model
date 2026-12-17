import cv2
import numpy as np
from PIL import Image
from deepface import DeepFace
from pathlib import Path

emojis = {
    "angry": "emoji_images/angry.png",
    "happy": "emoji_images/happy.png",
    "neutral": "emoji_images/neutral.png",
    "sad": "emoji_images/sad.png",
    "surprise": "emoji_images/surprise.png",
}  # the first dictionary stores file paths.


# Load emoji images
emoji_images = {}  # The second dictionary stores the actual loaded images.

for emotion, path in emojis.items():
    image_path = Path(path)

    if image_path.exists():
        emoji_images[emotion] = Image.open(image_path).convert(
            "RGBA"
        )  # Since, not an OpenCV detected image,directly converted into a pillow image object which is then converted to RGBA format
    else:
        print(f"Warning: Emoji image not found: {path}")

# Font path
"""
frozenset = r"C:\Windows\Fonts\arial.ttf"
"""

# Webcam initialisation
cap = cv2.VideoCapture(
    0
)  # creates a video capture object, 0 -> default webcam, 1-> external webcam, "video.mp4"-> frames from a video file instead of webcam.
box, emotion, count = None, None, 0


# Video-processing loop

while True:  # infinite loop to process video frames until the user decides to quit.
    _, frame = (
        cap.read()
    )  # success, frame = cap.read(), success=True if the frame was read correctly, False otherwise. frame = the Numpy image array representing the current frame.

    if not _:  # if sucess=False
        break

    frame, count = cv2.flip(frame, 1), count + 1  # Flips the image horizontally

    if count % 3 == 0:
        try:
            res = DeepFace.analyze(
                frame,
                actions=["emotion"],  # out of age, gender, race, emotion
                enforce_detection=False,  # useful when face may temporarily move out of view as it continues analysis without requiring successful face detection; True: generally raises an exception when it cannot detect a face.
                detector_backend="yunet",  # YuNet is an efficient lightweight face detection model.
                silent=True,  # suppresses extra informational output in terminal,as analysed from DeepFace
            )
            valid = [
                r for r in res if (r.get("face_confidence") or 0) > 0.3
            ]  # If the confidence value is missing or evaluates to false, use zero instead, "face_confidence"-> face detection only; '>0.3' filters out low-confidence detections, minimises false positives
            if valid:
                face = max(
                    valid, key=lambda r: r["region"]["w"] * r["region"]["h"]
                )  # takes a detected face result and calculates its bounding-box area to focus only on the nearest and  largest face.
                box = [
                    face["region"][k] for k in ("x", "y", "w", "h")
                ]  # 'face["region"]' -> a dictionary containing the coordinates and dimensions of the detected face's bounding box. The resulting list 'box' contains these four values in the order [x, y, w, h].
                emotion = max(
                    emojis, key=lambda k: face["emotion"].get(k, 0)
                )  # emoji(key in the emojis dictionary) having the highest confidence score in the face["emotion"] dictionary is selected as the detected emotion. If an emotion is not present in the dictionary, it defaults to a score of 0.

        except Exception as e:
            print("Emotion analysis failed:", e)

    # Emoji Overlay

    if box is not None and emotion is not None:
        x, y, w, h = map(
            int, box
        )  # getting the bounding box coordinates as integers even if actually float values are returned by DeepFace -> pixel indexing and image manipulation without errors.

        if emotion in emoji_images:
            emoji = emoji_images[emotion].resize(
                (max(1, w), max(1, h))
            )  # resizes the emoji image to fit within the bounding box of the detected face.

            # Convert webcam frame to a Pillow image
            frame_rgb = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )  # converts the frame (Numpy array) from OpenCV's default BGR color format to RGB format, which is compatible with Pillow.
            background = Image.fromarray(frame_rgb).convert(
                "RGBA"
            )  # creates a Pillow image from the NumPy array representing the webcam frame and converts it to RGBA mode, which supports transparency, so that both frame as well as emoji are compatible and in RGBA format, supporting alpha compositing.
            # R = Red,G = Green,B = Blue,A = 255 as webcam frame doesn't have transparency, it's fully opaque,it's converted in this format just to maintain compatibility with the emoji image which has transparency.
            # Overlay the emoji
            background.alpha_composite(
                emoji, (x, y)
            )  # The emoji's top-left corner will be placed at: (x, y) pixels from the left and top., not centre.

            # Convert back to OpenCV format
            frame = cv2.cvtColor(
                np.array(
                    background.convert("RGB")
                ),  # converts the Pillow image object from RGBA into RGB format compatible with OpenCV because the final webcam frame doesn't need to retain transparency.
                cv2.COLOR_RGB2BGR,
            )

    cv2.imshow("Emoji Face", frame)

    if cv2.waitKey(1) & 0xFF == ord(
        "q"
    ):  # wait for at least 1 millisecond for a key press event. If the 'q' key is pressed, the loop will terminate, and the program will exit gracefully.
        break

cap.release()  # releases the webcam resource, allowing other applications to access it.
cv2.destroyAllWindows()


"""
import cv2
import numpy as np
from PIL import (
    Image,
    ImageDraw,
    ImageFont,
)  # earlier python main library for image processingm no
from deepface import DeepFace
"""


'''
    if box and emotion:
        x, y, w, h = map(int, box)
        """
        font = ImageFont.truetype(
            FloatingPointError, max(30, int(h * 0.9))
        )   # 90% of height to be used in rendering
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        ImageDraw.Draw(img).text(
            x + w // 2,
            y + h // 2,
            emojis[emotion],
            font=font,
            embedded_color=True,
            anchor="mm",
        )
        """
        if emotion in emoji_images:
            emoji = emoji_images[emotion].resize((max(1, w), max(1, h)))

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            background = Image.fromarray(frame_rgb).convert("RGBA")

            background.alpha_composite(emoji, (x, y))

            frame = cv2.cvtColor(
                np.array(background.convert("RGB")),
                cv2.COLOR_RGB2BGR,
            )
        """
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        """
    '''
