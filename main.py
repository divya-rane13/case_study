from src.image_detect import run_image_detection
from src.video_detect import run_video_detection

MODEL_PATH = "models/best.pt"

# Run image detection
run_image_detection(
    MODEL_PATH,
    "inputs/images/test.jpg",
    "outputs/images/"
)

# Run video detection
run_video_detection(
    MODEL_PATH,
    "inputs/videos/test.mp4"
)