import cv2
import numpy as np
import os

def create_bouncing_ball_video(filename, width=640, height=480, fps=30, duration=10):
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    # "People" will be represented by tall rectangles
    num_people = 3
    people = []
    for _ in range(num_people):
        people.append({
            'x': np.random.randint(50, width-50),
            'y': np.random.randint(50, height-50),
            'dx': np.random.choice([-3, 3]),
            'dy': np.random.choice([-3, 3]),
            'color': (np.random.randint(100,255), np.random.randint(100,255), np.random.randint(100,255)),
            'w': 40,
            'h': 80
        })

    frames = int(fps * duration)

    for _ in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Add a floor line
        cv2.line(frame, (0, height-50), (width, height-50), (50, 50, 50), 2)

        for p in people:
            p['x'] += p['dx']
            p['y'] += p['dy']

            # Bounce
            if p['x'] <= 0 or p['x'] >= width - p['w']:
                p['dx'] *= -1
            if p['y'] <= 0 or p['y'] >= height - p['h']:
                p['dy'] *= -1

            # Draw a person-like rectangle
            cv2.rectangle(frame, (p['x'], p['y']), (p['x'] + p['w'], p['y'] + p['h']), p['color'], -1)
            # Add a "head"
            cv2.circle(frame, (p['x'] + p['w']//2, p['y'] + 10), 15, p['color'], -1)

        out.write(frame)

    out.release()
    print(f"Video saved to {filename}")

if __name__ == "__main__":
    os.makedirs('data/raw_videos', exist_ok=True)
    create_bouncing_ball_video('data/raw_videos/sample.avi')
