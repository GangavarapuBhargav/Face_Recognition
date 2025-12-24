import cv2 
import numpy as np
cap = cv2.VideoCapture(0)
face_data = []
name = []
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break 
    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break 
    face_data.append(frame)
    name.append(input("Enter the name of the person: "))
    if len(face_data) > 100:
        break 
face_data = np.array(face_data)
name = np.array(name)
np.save("face_data.npy", face_data)
np.save("name.npy", name)
print("Data saved successfully")
