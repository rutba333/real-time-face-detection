import cv2
#load the pre trained haar cascade class fier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


#initialize vider capture using(webcam)
cap=cv2.VideoCapture(0)

if not cap.isOpened():
    print("error:could not open webcam")
    exit()

while True:
    #capture frame-by-frame
    ret,frame=cap.read()
    if not ret:
        print('Error:Failed to capture image')
        break

#convert to frame image
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    faces=face_cascade.detectMultiScale(
      gray,
      scaleFactor=1.1,
      minNeighbors=5,
      minSize=(30,30)


    )

#draw rectangles around faces
    for (x,y,w,h) in faces:
      cv2.rectangle(frame,(x,y),(x+y,w+h),(255,0,0),2)
    #display the counts of faces
    font=cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame,f"People Count:{len(faces)}",(10,30),font,1,(255,0,0),2,cv2.LINE_AA)
   #display the frame with face detection and people count
    cv2.imshow("Face Tracking and Counting",frame)

#exit the loop when the 'q' key is pressed
    if cv2.waitKey(1)&0xFF==ord('q'):

      break

#release the webcam and close the window
cap.release()
cv2.destroyAllWindows()


