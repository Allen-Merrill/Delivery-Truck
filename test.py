"""
Raspberry Pi Camera Module 3 + Claude + Twilio.

The camera watches for motion. When motion is detected, the frame goes to Claude along with a
send_sms tool. If Claude sees a delivery or person, it calls the tool and Twilio sends the text.
If not, Claude doesn't call the tool and nothing is sent.

Setup on the Pi (Raspberry Pi OS Bookworm):
    sudo apt install -y python3-picamera2 python3-opencv
    pip install anthropic twilio --break-system-packages

Environment variables you MUST set on the Pi:
    ANTHROPIC_API_KEY
    TWILIO_AUTH_TOKEN
(TWILIO_ACCOUNT_SID, TWILIO_FROM and ALERT_TO are pre-filled below but can be overridden.)

Run:
    python3 pi_camera_claude_twilio.py
"""

import base64
import os
import time

import anthropic
import cv2
from picamera2 import Picamera2
from twilio.rest import Client

MODEL = "claude-sonnet-5-5"
MOTION_PIXELS = 4000
COOLDOWN_SECONDS = 60

claude = anthropic.Anthropic()
TWILIO_SID = os.environ.get("TWILIO_ACCOUNT_SID", "")
TWILIO_FROM = os.environ.get("TWILIO_FROM", "")
ALERT_TO = os.environ.get("ALERT_TO", "")

# The auth token is a secret, so it is NOT stored in this file. Set it on the Pi with:
#   export TWILIO_AUTH_TOKEN="your_new_token"
twilio = Client(TWILIO_SID, os.environ["TWILIO_AUTH_TOKEN"])

TOOLS = [{
    "name": "send_sms",
    "description": "Text the warehouse manager. Only use this when a person or a delivery "
                   "is clearly visible in the camera frame.",
    "input_schema": {
        "type": "object",
        "properties": {
            "message": {"type": "string",
                        "description": "Short SMS (under 160 chars) describing what the camera sees."}
        },
        "required": ["message"],
    },
}]

SYSTEM = ("You monitor a warehouse loading-area camera. You get a frame whenever motion is "
          "detected. If a person or a delivery (driver, truck, packages) is visible, call "
          "send_sms with a short description. If it is just shadows, lighting, or animals, "
          "do not send anything; reply 'no alert'.")


def send_sms(message):
    # Recipient is fixed in code so Claude can't text arbitrary numbers.
    msg = twilio.messages.create(
        body=f"Camera alert: {message}",
        from_=TWILIO_FROM,
        to=ALERT_TO,
    )
    return msg.sid


def review_frame(frame_bgr):
    """Show Claude the frame. Returns True if an SMS was sent."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    img_b64 = base64.standard_b64encode(buf.tobytes()).decode()

    resp = claude.messages.create(
        model=MODEL,
        max_tokens=300,
        system=SYSTEM,
        tools=TOOLS,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image",
                 "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                {"type": "text", "text": "Motion detected. Review this frame."},
            ],
        }],
    )

    for block in resp.content:
        if block.type == "tool_use" and block.name == "send_sms":
            print(f"Claude is sending SMS: {block.input['message']!r}")
            print("Twilio SID:", send_sms(block.input["message"]))
            return True

    print("Claude chose not to alert.")
    return False


def main():
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"size": (1280, 720), "format": "RGB888"}))
    cam.start()
    time.sleep(2)

    prev_gray = None
    last_alert = 0.0
    print("Watching... Ctrl+C to stop.")

    try:
        while True:
            frame = cam.capture_array()
            gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)

            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                moving = cv2.countNonZero(thresh)

                if moving > MOTION_PIXELS and time.time() - last_alert > COOLDOWN_SECONDS:
                    print(f"Motion ({moving} px), asking Claude...")
                    if review_frame(frame):
                        last_alert = time.time()

            prev_gray = gray
            time.sleep(0.2)
    finally:
        cam.stop()


if __name__ == "__main__":
    main()