import torch
import cv2
import numpy as np
from utils.label import Label

def box_to_xyxy(box):
	return torch.round(box.xyxy).to(dtype=int).cpu().numpy()[0]

# Draw the predicted bounding box
def draw_pred(img, xyxy, color=(0, 0, 0), thickness=3):
	left, top, right, bottom = xyxy
	# draw bounding box
	cv2.rectangle(img, (left, top), (right, bottom), color, thickness)

# Draw the predicted bounding box
def draw_pred_box(img, box, color = (0, 0, 0), thickness = 3):
	draw_pred(img, box_to_xyxy(box))

def crop_region(img, box):
	xyxy = box_to_xyxy(box)

	cropped = img[xyxy[1]:xyxy[3], xyxy[0]:xyxy[2], :].copy()

	return cropped

def write_to_img(img, xyxy_lp, text, txt_color=(0,0,0), bg_color=(255,255,255), font_size=1, font_thickness=3):
	height_img, width_img, _ = img.shape

	# get font
	font = cv2.FONT_HERSHEY_SIMPLEX

	# get required size for text
	width_text, height_text = cv2.getTextSize(text, font, font_size, font_thickness)[0]

	# get box coords
	left_box, top_box, _, _ = xyxy_lp

	# calc points
	bottom_left_point = (left_box, top_box)
	top_right_point = (left_box + width_text, top_box - height_text)

	# offset the position of the text if it would be out of screen
	offset = min(width_img - (top_right_point[0]), 0), -min(top_right_point[1], 0)

	# add offset
	bottom_left_point = (bottom_left_point[0] + offset[0], bottom_left_point[1] + offset[1])
	top_right_point = (top_right_point[0] + offset[0], top_right_point[1] + offset[1])

	cv2.rectangle(img, bottom_left_point, top_right_point, bg_color, -1)	
	cv2.putText(img, text, bottom_left_point, font, font_size, txt_color, font_thickness)

def vehicle_detection(img, car_model):
  results = car_model([img])
  
  img_vehicles = []
  box_vehicles = []

  for result in results:
    for box in result.boxes:
      if box.cls in [2, 5, 7]:  # if class of box is car, bus or truck
        img_vehicles.append(crop_region(result.orig_img, box))
        box_vehicles.append(box)
  
  return img_vehicles, box_vehicles

def lp_detection(img_vehicle, lp_model):
  results = lp_model([img_vehicle])
  
  img_licenseplates = []
  box_licenseplates = []

  for result in results:
    for box in result.boxes:
      img_licenseplates.append(crop_region(result.orig_img, box))
      box_licenseplates.append(box)
  
  return img_licenseplates, box_licenseplates

def dknet_label_conversion(R,img_width,img_height, classes):
	WH = np.array([img_width,img_height],dtype=float)
	L  = []
	for r in R:
		center = np.array(r[2][:2])/WH
		wh2 = (np.array(r[2][2:])/WH)*.5
		L.append(Label(ord(classes[r[0]]),tl=center-wh2,br=center+wh2,prob=r[1]))
	return L

# Remove the bounding boxes with low confidence using non-maxima suppression
def postprocess(frame, outs, confThreshold, nmsThreshold=0.4):
  frameHeight = frame.shape[0]
  frameWidth = frame.shape[1]

  classIds = []
  confidences = []
  boxes = []
  # Scan through all the bounding boxes output from the network and keep only the
  # ones with high confidence scores. Assign the box's class label as the class with the highest score.
  classIds = []
  confidences = []
  boxes = []
  predictions = []

  for out in outs:
    for detection in out:
      scores = detection[5:]
      classId = np.argmax(scores)
      confidence = scores[classId]
      if confidence > confThreshold:
        center_x = int(detection[0] * frameWidth)
        center_y = int(detection[1] * frameHeight)
        width = int(detection[2] * frameWidth)
        height = int(detection[3] * frameHeight)
        left = int(center_x - width / 2)
        top = int(center_y - height / 2)
        classIds.append(classId)
        confidences.append(float(confidence))
        boxes.append([left, top, width, height])

  # Perform non maximum suppression to eliminate redundant overlapping boxes with
  # lower confidences.
  if nmsThreshold:
    indices = cv2.dnn.NMSBoxes(boxes, confidences, confThreshold, nmsThreshold)
  else:
    indices = [x for x in range(len(boxes))]

  for i in indices:
    box = boxes[i]
    left = box[0]
    top = box[1]
    width = box[2]
    height = box[3]
    predictions.append([classIds[i], confidences[i], [left, top, left + width, top + height]])

  return predictions

# Get the names of the output layers
def getOutputsNames(net):
  """ Get the names of the output layers.
  
  Generally in a sequential CNN network there will be 
  only one output layer at the end. In the YOLOv3 
  architecture, there are multiple output layers giving
  out predictions. This function gives the names of the 
  output layers. An output layer is not connected to 
  any next layer.
  
  Args
    net : neural network
  """
  # Get the names of all the layers in the network
  layersNames = net.getLayerNames()
  # Get the names of the output layers, i.e. the layers with unconnected outputs
  return [layersNames[i - 1] for i in net.getUnconnectedOutLayers()]