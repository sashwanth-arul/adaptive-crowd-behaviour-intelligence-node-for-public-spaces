from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
import numpy as np
from collections import deque
import time

app = Flask(__name__)

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(1)

history = deque(maxlen=30)
prev_centers = []
prev_total = 0
stats = {}

# 🌍 GEO
LAT = 13.0827
LON = 80.2707
LOCATION = "Chennai Public Space"

def generate_frames():
    global prev_centers, prev_total, stats

    while True:
        start = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame,(500,350))
        h,w,_ = frame.shape

        mid_x, mid_y = w//2, h//2

        results = model(frame, conf=0.4, imgsz=320)

        z1=z2=z3=z4=0
        centers=[]
        speeds=[]

        for r in results:
            for box in r.boxes:
                if int(box.cls[0])==0:
                    x1,y1,x2,y2 = map(int,box.xyxy[0])
                    cx,cy = (x1+x2)//2,(y1+y2)//2

                    centers.append((cx,cy))
                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                    if cx<mid_x and cy<mid_y: z1+=1
                    elif cx>=mid_x and cy<mid_y: z2+=1
                    elif cx<mid_x and cy>=mid_y: z3+=1
                    else: z4+=1

        # 🔥 HEATMAP
        heat = np.zeros((h,w),dtype=np.float32)
        for cx,cy in centers:
            heat[cy,cx]+=1

        heat = cv2.GaussianBlur(heat,(35,35),0)
        if heat.max()!=0:
            heat/=heat.max()

        heat = np.uint8(255*heat)
        heat = cv2.applyColorMap(heat,cv2.COLORMAP_JET)
        frame = cv2.addWeighted(frame,0.6,heat,0.4,0)

        # SPEED
        for i,(cx,cy) in enumerate(centers):
            if i<len(prev_centers):
                px,py = prev_centers[i]
                d = np.sqrt((cx-px)**2+(cy-py)**2)
                speeds.append(d)

        avg_speed = np.mean(speeds) if speeds else 0

        if avg_speed>20:
            behavior="RUNNING / PANIC"
        elif len(centers)>prev_total+3:
            behavior="SUDDEN INCREASE"
        else:
            behavior="NORMAL"

        prev_centers = centers
        total = len(centers)
        history.append(total)

        if total<=2:
            density,state="LOW","SAFE"
        elif total<=5:
            density,state="MEDIUM","MODERATE"
        elif total<=8:
            density,state="HIGH","RISKY"
        else:
            density,state="CRITICAL","DANGEROUS"

        prev_total = total

        zones=[z1,z2,z3,z4]
        busiest = zones.index(max(zones))+1

        fps = round(1/(time.time()-start),2)

        stats = {
            "z1":z1,"z2":z2,"z3":z3,"z4":z4,
            "total":total,
            "density":density,
            "state":state,
            "busiest":busiest,
            "behavior":behavior,
            "speed":round(avg_speed,2),
            "fps":fps,
            "lat":LAT,
            "lon":LON,
            "location":LOCATION
        }

        cv2.line(frame,(mid_x,0),(mid_x,h),(255,255,255),2)
        cv2.line(frame,(0,mid_y),(w,mid_y),(255,255,255),2)

        _,buffer=cv2.imencode('.jpg',frame)
        frame=buffer.tobytes()

        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+frame+b'\r\n')

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/video')
def video():
    return Response(generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stats')
def stats_api():
    return jsonify(stats)

@app.route('/history')
def history_api():
    return jsonify(list(history))

if __name__=="__main__":
    app.run(debug=False)