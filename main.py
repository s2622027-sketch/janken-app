
import cv2
import mediapipe as mp
import pygame
import random
import time
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).parent
SOUND_DIR = BASE_DIR / "assets" / "sounds"
MODEL_PATH = BASE_DIR / "assets" / "models" / "hand_landmarker.task"

HANDS = ["グー", "チョキ", "パー"]
EMOJIS = {"グー": "✊", "チョキ": "✌️", "パー": "✋"}

pygame.mixer.init()


def play_sound(filename):
    path = SOUND_DIR / filename
    sound = pygame.mixer.Sound(str(path))
    sound.play()
    pygame.time.wait(int(sound.get_length() * 1000) + 200)


def recognize_hand(landmarks):
    fingers = [(8, 6), (12, 10), (16, 14), (20, 18)]
    finger_states = []

    for tip, joint in fingers:
        finger_states.append(landmarks[tip].y < landmarks[joint].y)

    extended = sum(finger_states)

    if extended == 0:
        return "グー"
    elif finger_states == [True, True, False, False]:
        return "チョキ"
    elif extended == 4:
        return "パー"

    return None


def capture_hand(cap, landmarker):
    print("\nカメラに手を向けてね！")
    print("手のひらをカメラに向けて、2秒間ポーズを保ってね。")

    results = []
    start_time = time.time()

    while time.time() - start_time < 2.5:
        ret, frame = cap.read()

        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = time.monotonic_ns() // 1_000_000
        result = landmarker.detect_for_video(mp_image, timestamp)

        if result.hand_landmarks:
            gesture = recognize_hand(result.hand_landmarks[0])
            if gesture:
                results.append(gesture)

    if results:
        hand, count = Counter(results).most_common(1)[0]
        if count / len(results) >= 0.5:
            return hand

    return None


def judge(user, computer):
    if user == computer:
        return "あいこ"

    if (
        (user == "グー" and computer == "チョキ")
        or (user == "チョキ" and computer == "パー")
        or (user == "パー" and computer == "グー")
    ):
        return "勝ち"

    return "負け"


def main():
    print("=" * 35)
    print("       じゃんけんゲーム")
    print("=" * 35)
    print("カメラを使ったじゃんけんゲームです！")

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("カメラを開けませんでした。")
        print("カメラの使用許可を確認してください。")
        return

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            round_number = 1
            history = []

            while True:
                print(f"\n---------- 第{round_number}回戦 ----------")

                if round_number == 1:
                    play_sound("janken.wav")
                else:
                    play_sound("aiko.wav")

                user_hand = capture_hand(cap, landmarker)

                if user_hand is None:
                    print("手を認識できなかったよ！")
                    print("もう一度やってみよう。")
                    continue

                computer_hand = random.choice(HANDS)
                result = judge(user_hand, computer_hand)

                print("\n========== 結果 ==========")
                print(f"あなた：{EMOJIS[user_hand]} {user_hand}")
                print(f"PC：{EMOJIS[computer_hand]} {computer_hand}")

                history.append(result)

                if result == "あいこ":
                    print("あいこ！もう一回！")
                    round_number += 1
                    continue

                elif result == "勝ち":
                    print("あなたの勝ち！")
                    play_sound("win.wav")

                else:
                    print("あなたの負け！")
                    play_sound("lose.wav")

                break

            # 対戦履歴
            print("\n========== 対戦履歴 ==========")
            for i, item in enumerate(history, 1):
                print(f"{i}回目：{item}")

            # 成績集計（追加機能）
            print("\n========== 成績発表 ==========")
            print(f"勝ち：{history.count('勝ち')}回")
            print(f"負け：{history.count('負け')}回")
            print(f"あいこ：{history.count('あいこ')}回")

            print("\nゲーム終了！遊んでくれてありがとう！")

    finally:
        cap.release()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
