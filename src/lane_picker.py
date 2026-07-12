import cv2, json, os, numpy as np

img_path = "runs/frame/frame_000001.png"
if not os.path.exists(img_path):
    raise SystemExit("Frame not found. Run save_carla_frame.py first.")

img = cv2.imread(img_path)
clone = img.copy()

polygons = []
current = []

def redraw():
    canvas = clone.copy()

    # draw finished polygons
    for poly in polygons:
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(canvas, [pts], True, (0,255,0), 2)

    # draw current polygon
    for (x,y) in current:
        cv2.circle(canvas, (x,y), 4, (0,0,255), -1)

    cv2.imshow("Lane Picker", canvas)

def mouse(event, x, y, flags, param):
    global current, polygons

    if event == cv2.EVENT_LBUTTONDOWN:
        current.append((x,y))
        redraw()

    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(current) >= 3:
            polygons.append(current.copy())
            current = []
        redraw()

cv2.namedWindow("Lane Picker")
cv2.setMouseCallback("Lane Picker", mouse)
redraw()

print("Left-click = add point")
print("Right-click = finish polygon")
print("Press S = save")
print("Press Q = quit without saving")

while True:
    k = cv2.waitKey(0) & 0xFF

    if k in [ord('s'), ord('S')]:
        os.makedirs("runs", exist_ok=True)
        with open("runs/lane_polygons.json", "w") as f:
            json.dump(polygons, f)
        print("Saved polygons to runs/lane_polygons.json")

    elif k in [ord('q'), ord('Q')]:
        break

cv2.destroyAllWindows()
