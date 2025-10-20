# Fluorescent Vision AI

**Author:** Luar Muñoz  
**Location:** Durango, México  
**Project type:** Experimental Neural Vision Translator  
**Language:** Python  

---

## 🌐 Overview

**Fluorescent Vision AI** is a neural-based system designed to interpret dynamic fluorescent light patterns and translate them into measurable waveforms and data sequences.

This prototype was developed in **Durango, México**, combining advanced **computer vision**, **signal processing**, and **AI neural feedback**.

---

## 🧩 Core Example

```python
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image

# Simulated fluorescent pattern recognition
class FluorescentVisionNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 8, 3, padding=1)
        self.relu = torch.nn.ReLU()
        self.fc = torch.nn.Linear(8 * 64 * 64, 3)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = x.view(x.size(0), -1)
        return torch.softmax(self.fc(x), dim=1)

# Test with synthetic pattern
def generate_pattern(size=64):
    img = np.zeros((size, size), np.uint8)
    cv2.circle(img, (32, 32), 20, 255, 2)
    cv2.line(img, (0, 32), (64, 32), 128, 1)
    return Image.fromarray(img)

# Inference simulation
model = FluorescentVisionNet()
pattern = generate_pattern()
tensor = transforms.ToTensor()(pattern).unsqueeze(0)
output = model(tensor)

print("Neural output:", output.detach().numpy())
