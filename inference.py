import pickle
import time
from enum import Enum, auto

import cv2
import numpy as np
import pibot
import sklearn

STOP_WAIT = 5
STOP_COOLDOWN = 3
SPEED_BOOST_TIME = 2
SHEEP_CLEAR_FRAMES = 5
BLUE_CONFIRM_FRAMES = 3     # consecutive blue frames needed to start a hold
ROAD_RELEASE_FRAMES = 8     # consecutive road frames that cancel a hold
STOP_CONFIRM_FRAMES = 2     # consecutive stop frames needed to trigger the stop wait
SPEED_CONFIRM_FRAMES = 2    # consecutive speed frames needed to trigger the boost

MODEL_PATH = "svm_model_aug.pkl"
IMG_SIZE = (32, 24)         # (width, height) - MUST match IMG_SIZE in training_svm.py
SAVE_DEBUG_FRAME = True     # saves the first camera frame as check.jpg to verify colour order

# Order must match the label encoding used during training (alphabetical).
CLASS_NAMES = ["blue_light", "road", "sheep", "speed", "stop", "yellow_light"]


class State(Enum):
    SHEEP = auto()      # sheep visible (or only just gone): full stop
    BLUE_HOLD = auto()  # blue light seen, waiting for yellow
    STOP_SIGN = auto()  # 5 second STOP sign wait
    BOOST = auto()      # 2 second speed boost
    DRIVE = auto()      # normal low-speed line following (includes "road")


def apply_state(state):
    if state in (State.SHEEP, State.BLUE_HOLD, State.STOP_SIGN):
        pibot.lfStop()
    else:
        pibot.lfStart()
        if state is State.BOOST:
            pibot.lfSpeedHigh()
        else:
            pibot.lfSpeedLow()


def main():
    print("scikit-learn version on this Pi:", sklearn.__version__, "(model was saved with 1.8.0)")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    expected = IMG_SIZE[0] * IMG_SIZE[1] * 3
    assert model.n_features_in_ == expected, \
        f"Model expects {model.n_features_in_} features but IMG_SIZE gives {expected}"

    assert list(model.classes_) == list(range(len(CLASS_NAMES))), \
        "CLASS_NAMES does not match the trained model's classes"

    stop_until = 0.0
    stop_cooldown_until = 0.0
    speed_until = 0.0
    sheep_clear = SHEEP_CLEAR_FRAMES
    blue_hold = False
    blue_streak = 0
    road_streak = 0
    stop_streak = 0
    speed_streak = 0
    debug_saved = not SAVE_DEBUG_FRAME
    previous_class = None
    last_state = None

    try:
        pibot.lfInit()
        pibot.lfSpeedLow()
        pibot.camInit()
        pibot.lfStart()

        while True:
            now = time.monotonic()

            frame = pibot.camWait()
            if not debug_saved:
                # Open check.jpg: if the blue light looks ORANGE, camWait() already
                # returns RGB, so delete the cvtColor line below.
                cv2.imwrite("check.jpg", frame)
                debug_saved = True

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # INTER_AREA smooths when shrinking, like PIL's resize used in training
            image = cv2.resize(image, IMG_SIZE, interpolation=cv2.INTER_AREA)
            image = image.astype(np.float32) / 255.0
            image = image.flatten().reshape(1, -1)

            prediction = int(model.predict(image)[0])
            class_name = CLASS_NAMES[prediction]
            print("Predicted class:", class_name, f"({prediction})")

            # Sheep counter
            if class_name == "sheep":
                sheep_clear = 0
            else:
                sheep_clear = min(sheep_clear + 1, SHEEP_CLEAR_FRAMES)

            # Blue/yellow latch with debounce and a false-latch escape
            blue_streak = blue_streak + 1 if class_name == "blue_light" else 0
            road_streak = road_streak + 1 if class_name == "road" else 0
            stop_streak = stop_streak + 1 if class_name == "stop" else 0
            speed_streak = speed_streak + 1 if class_name == "speed" else 0

            if class_name == "yellow_light":
                blue_hold = False
            elif blue_streak >= BLUE_CONFIRM_FRAMES:
                blue_hold = True
            elif blue_hold and road_streak >= ROAD_RELEASE_FRAMES:
                print("Releasing blue hold: only road seen, assuming false trigger")
                blue_hold = False

            # STOP sign timer (once per sign, after STOP_CONFIRM_FRAMES in a row)
            if (stop_streak == STOP_CONFIRM_FRAMES
                    and now >= stop_cooldown_until):
                stop_until = now + STOP_WAIT
                stop_cooldown_until = stop_until + STOP_COOLDOWN

            # Speed boost timer (once per sign, after SPEED_CONFIRM_FRAMES in a row)
            if speed_streak == SPEED_CONFIRM_FRAMES:
                speed_until = now + SPEED_BOOST_TIME

            previous_class = class_name

            # Priority: sheep > blue hold > stop sign > boost > drive
            if sheep_clear < SHEEP_CLEAR_FRAMES:
                state = State.SHEEP
            elif blue_hold:
                state = State.BLUE_HOLD
            elif now < stop_until:
                state = State.STOP_SIGN
            elif now < speed_until:
                state = State.BOOST
            else:
                state = State.DRIVE

            if state is not last_state:
                print("State:", state.name)
                last_state = state
            apply_state(state)

    finally:
        pibot.robot.stop()
        pibot.lfStop()
        pibot.lfDeinit()
        pibot.camDeinit()


if __name__ == "__main__":
    main()