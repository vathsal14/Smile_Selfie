import cv2

video = cv2.VideoCapture(0)
faceCascade = cv2.CascadeClassifier("dataset\\haarcascade_frontalface_default.xml")
smileCascade = cv2.CascadeClassifier("dataset\\haarcascade_smile.xml")
cnt=500

while True:
    success,img = video.read()
    grayImg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(grayImg,1.1,4)
    keyPressed = cv2.waitKey(1)
    
    smile_detected_in_frame = False # Flag to ensure only one image is saved per frame

    for (x,y,w,h) in faces:
        img = cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,0),3)
        
        # Region of Interest for smile detection (within the face)
        roi_gray = grayImg[y:y+h, x:x+w]
        roi_color = img[y:y+h, x:x+w]

        smiles = smileCascade.detectMultiScale(roi_gray,1.8,15)
        
        if len(smiles) > 0 and not smile_detected_in_frame:
            if cnt < 503:
                print("Image "+str(cnt)+"Saved")
                path='./images/smile_selfie_'+str(cnt)+'.jpg'
                cv2.imwrite(path,img)
                cnt +=1
                smile_detected_in_frame = True # Set flag to true after saving one image
                cv2.waitKey(500) # Add a delay after saving an image

        for (sx,sy,sw,sh) in smiles:
            cv2.rectangle(roi_color,(sx,sy),(sx+sw,sy+sh),(100,100,100),5)
                
    cv2.imshow('live video',img)
    if(keyPressed & 0xFF==ord('q')):
        break
    
    if(cnt>=503): # Move this check outside the inner loops to break the main loop
        break

video.release()                                  
cv2.destroyAllWindows()
