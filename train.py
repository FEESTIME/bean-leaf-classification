"""Train a three-class bean leaf CNN on the supplied splits."""
import argparse, json, random, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]
SIZE = 96
ROOT = Path(__file__).resolve().parent

class LeafCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        channels=[3,24,48,96]
        for a,b in zip(channels,channels[1:]):
            layers.extend([nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),
                           nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(96,3))
    def forward(self,x):
        return self.head(self.features(x))

def read_image(path):
    with Image.open(path) as im:
        a=np.asarray(ImageOps.fit(im.convert("RGB"),(SIZE,SIZE)),dtype=np.float32)/255
    return torch.from_numpy(a.copy()).permute(2,0,1)

def load_split(root, split):
    xs=[]; ys=[]; hashes=set(); skipped=0
    for label,cls in enumerate(CLASSES):
        for p in sorted((root/split/cls).iterdir()):
            if p.suffix.lower() not in {".jpg",".jpeg",".png"}: continue
            try:
                x=read_image(p)
                h=hashlib.sha256(p.read_bytes()).hexdigest()
                if h in hashes: skipped+=1; continue
                hashes.add(h); xs.append(x); ys.append(label)
            except (OSError,ValueError): skipped+=1
    return TensorDataset(torch.stack(xs),torch.tensor(ys)),hashes,skipped

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--epochs",type=int,default=20)
    args=parser.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(4)
    out=ROOT/"results"; out.mkdir(exist_ok=True)
    train,ht,st=load_split(args.data,"train")
    val,hv,sv=load_split(args.data,"validation")
    test,he,se=load_split(args.data,"test")
    if ht & hv or ht & he or hv & he: raise ValueError("Exact duplicates across supplied splits")
    loaders=[DataLoader(d,batch_size=32,shuffle=(i==0),num_workers=0) for i,d in enumerate([train,val,test])]
    model=LeafCNN()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loss_fn=nn.CrossEntropyLoss()
    best=-1; history=[]; best_state=None
    for epoch in range(args.epochs):
        stats=[]
        for phase,loader in enumerate(loaders[:2]):
            model.train(phase==0); correct=0; total=0; loss_sum=0
            with torch.set_grad_enabled(phase==0):
                for x,y in loader:
                    if phase==0 and random.random()<.5: x=x.flip(3)
                    logits=model(x); loss=loss_fn(logits,y)
                    if phase==0:
                        opt.zero_grad(); loss.backward(); opt.step()
                    loss_sum+=loss.item()*len(y); correct+=(logits.argmax(1)==y).sum().item(); total+=len(y)
            stats.append((loss_sum/total,correct/total))
        history.append({"epoch":epoch+1,"train_loss":stats[0][0],"train_acc":stats[0][1],"val_loss":stats[1][0],"val_acc":stats[1][1]})
        print(history[-1],flush=True)
        if stats[1][1]>best:
            best=stats[1][1]
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    truth=[]; pred=[]
    with torch.no_grad():
        for x,y in loaders[2]:
            truth.extend(y.tolist()); pred.extend(model(x).argmax(1).tolist())
    result={"classes":CLASSES,"train":len(train),"validation":len(val),"test":len(test),
            "skipped":[st,sv,se],"best_validation_accuracy":best,
            "test_accuracy":accuracy_score(truth,pred),"test_macro_f1":f1_score(truth,pred,average="macro")}
    torch.save({"state_dict":best_state,"classes":CLASSES,"size":SIZE},out/"leaf_cnn.pt")
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    (out/"history.json").write_text(json.dumps(history,indent=2))
    (out/"classification.txt").write_text(classification_report(truth,pred,target_names=CLASSES,zero_division=0))
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for a,metric in zip(ax,["loss","acc"]):
        for split in ["train","val"]: a.plot([h["epoch"] for h in history],[h[split+"_"+metric] for h in history],label=split)
        a.set_title(metric); a.set_xlabel("Epoch"); a.legend()
    fig.tight_layout(); fig.savefig(out/"training.png",dpi=150); plt.close(fig)
    from sklearn.metrics import ConfusionMatrixDisplay
    ConfusionMatrixDisplay(confusion_matrix(truth,pred),display_labels=CLASSES).plot(cmap="Blues",xticks_rotation=25)
    plt.tight_layout(); plt.savefig(out/"confusion.png",dpi=150); plt.close()
    print(json.dumps(result,indent=2))

if __name__=="__main__": main()
