# ID: k12537165

from shiny.express import input, render, ui
from shiny import reactive
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd

#following codes for the model than for the shiny
#everything for the model i just copied from the first part of my assigment
class CovNet(nn.Module):
    def __init__(self):
        super(CovNet,self).__init__()
        self.conv1=nn.Conv2d(3,32,3,padding=1,bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1=nn.MaxPool2d(2,2)

        self.conv2=nn.Conv2d(32,64,3, padding=1,bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, 3, padding=1,bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.conv4 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(2, 2)

        self.fc1=nn.Linear(256*4*4,512)
        self.dropout = nn.Dropout(0.4)
        self.fc2=nn.Linear(512,128)
        self.fc3=nn.Linear(128,10)


    def forward(self,x):

        out = self.pool1(F.relu(self.bn1(self.conv1(x))))
        out = self.pool2(F.relu(self.bn2(self.conv2(out))))
        out = self.pool3(F.relu(self.bn3(self.conv3(out))))
        out = self.pool4(F.relu(self.bn4(self.conv4(out))))

        out = out.view(-1,256*4*4)
        out = self.dropout(F.relu(self.fc1(out)))
        out = self.dropout(F.relu(self.fc2(out)))
        out = self.fc3(out)

        return out

final_dict = {
    0: 'AnnualCrop',
    1: 'Forest',
    2: 'HerbaceousVegetation',
    3: 'Highway', 
    4: 'Industrial', 
    5: 'Pasture', 
    6: 'PermanentCrop', 
    7: 'Residential', 
    8: 'River',
    9: 'SeaLake'}

val_transform = transforms.Compose([transforms.ToTensor(),
                                    transforms.Resize((64, 64)),
                                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                          std=[0.229, 0.224, 0.225])])



DEVICE = torch.device('cpu') 
model = CovNet()
state_dict = torch.load("best_model.pth", map_location=DEVICE)
_ = model.load_state_dict(state_dict)
_ = model.eval()




#following codes for shiny
#whole window size
ui.page_opts(title="Satellite Image Classifier", fillable=True)

# slidebar
with ui.sidebar(open="always"):
    ui.h3("Upload image")
    
    ui.input_file("image_upload", "Select satellite image", accept=[".jpg", ".jpeg", ".png"])
    
    # Predict class button
    ui.input_action_button("predict_btn", "Predict class", class_="btn-secondary") #secondary because of the example


#it runs only if u click the button
@reactive.calc
@reactive.event(input.predict_btn)
def process_image():
    file_infos = input.image_upload()
    if not file_infos:
        return None #waiting for image
    
    img_path = file_infos[0]["datapath"]
    
    image = Image.open(img_path).convert("RGB")
    img_tensor = val_transform(image)
    img_batch = img_tensor.unsqueeze(0)
    
    with torch.no_grad():
        logits = model(img_batch)
    
    probs = F.softmax(logits, dim=1)[0]
    predicted_idx = torch.argmax(probs)
    confidence = probs[predicted_idx]

    return {
        "img_path": img_path,
        "pred_class": final_dict[predicted_idx.item()],
        "confidence": confidence.item(),
        "all_probs": probs.cpu().numpy()
    }


# 2. column
with ui.layout_columns(col_widths=(6, 6)):
    
    # the picture 
    with ui.card():
        ui.card_header("Image")
        
        @render.image
        def show_uploaded_image():
            data = process_image()
            if not data:
                return None
            return {
                "src": data["img_path"],
                "width": "100%", #it makes the picture fill the whole box
                "alt": "Uploaded image"
            }
            
    # 3. column
    with ui.card():
        ui.card_header("Class Probabilities")
        
        @render.table
        def probability_table():
            data = process_image()
            if not data:
                return None
            
            probs_array = data["all_probs"]
            table_data = []
            
            for i, prob in enumerate(probs_array):
                category_name = final_dict[i]
                prob_val = round(float(prob), 4)
                table_data.append([category_name, prob_val])
                
            df = pd.DataFrame(table_data, columns=['Class', 'Probability'])
            df = df.sort_values(by='Probability', ascending=False).reset_index(drop=True)
            
            return df


# the box in the buttom of the window
with ui.card():
    ui.card_header("Prediction")
    
    @render.text
    def result_text():
        data = process_image()
        if not data:
            return ""
        
        return f"Predicted Class: {data['pred_class']} (Confidence: {data['confidence'] * 100:.2f}%)"