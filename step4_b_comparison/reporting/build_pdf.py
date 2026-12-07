"""Render the Korean team report from the same numeric records as the workbook."""
import json
import sys
from pathlib import Path
from statistics import fmean

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = "--preview" in sys.argv
DATA = ROOT / ("tmp/table_preview" if PREVIEW else "report")
raw = json.loads((DATA/"tables.json").read_bytes())
tables = {k:[dict(zip(v["headers"],r)) for r in v["rows"]] for k,v in raw.items()}
sel = json.loads((ROOT/"results/validation_selection.json").read_bytes())
keys = {"baseline":"B1 기본","wide":"채널 확대","lr":"학습률 조정","weight_decay":"Regularization",
        "augmentation":"데이터 증강","stopping":"학습 중단"}
names = list(dict.fromkeys(r["후보"] for r in tables["A"]))
base, win = keys["baseline"], keys[sel["winner"]]
if win not in names: raise ValueError("Wait until the selected model has verified research metrics.")
pilot = "cifar10_seed21_S1"
W,H = landscape(A4)
L,R = 36,W-36
ink, muted, navy, blue, green, line, light = "#182F43","#42566A","#163B63","#265F92","#12644F","#CFDCE6","#F0F5F9"
pdfmetrics.registerFont(TTFont("MG","C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("MGB","C:/Windows/Fonts/malgunbd.ttf"))
dest = DATA/"layout_preview.pdf" if PREVIEW else ROOT.parent/"output/pdf/B_STEP4_B_모델개선_5항목_비교.pdf"
dest.parent.mkdir(exist_ok=True,parents=True)
cv=Canvas(str(dest),pagesize=(W,H),pageCompression=1)
cv.setTitle("STEP4 B. 모델 개선 다섯 항목 비교")
cv.setAuthor("Project 6 · B 모델 실험")


def rows(sheet,**match):
    return [r for r in tables[sheet] if all(r[k]==v for k,v in match.items())]


def one(sheet,**match):
    found=rows(sheet,**match)
    if len(found)!=1: raise ValueError((sheet,match,len(found)))
    return found[0]


def mean(sheet,k,**match):
    return fmean(r[k] for r in rows(sheet,**match))


def m2(name,**extra):
    return {"후보":name,"방법":"M2","예측 기준":"CNN","Reference 정책":"paired_original",**extra}


def perc(n): return f"{100*n:.2f}"
def sign(n,d=2): return f"{n:+.{d}f}" if abs(n)>=0.5*10**(-d) else f"{0:.{d}f}"
def num(n,d=3): return "—" if n is None else f"{n:.{d}f}"


def txt(x,t,s,size=10,color=ink,bold=False,align="l"):
    font="MGB" if bold else "MG"
    cv.setFont(font,size);cv.setFillColor(HexColor(color))
    {"l":cv.drawString,"r":cv.drawRightString,"c":cv.drawCentredString}[align](x,H-t,s)


def rule(x1,x2,t,color=line,width=.55):
    cv.setStrokeColor(HexColor(color));cv.setLineWidth(width);cv.line(x1,H-t,x2,H-t)


def rect(x,t,w,h,color):
    cv.setFillColor(HexColor(color));cv.rect(x,H-t-h,w,h,fill=1,stroke=0)


def paragraph(text,t,x=L,w=None,size=10,leading=16,color=ink,bold=False):
    w=R-x if w is None else w
    font="MGB" if bold else "MG"
    for para in text.split("\n"):
        line_text=""
        for word in para.split():
            trial=(line_text+" "+word).strip()
            if line_text and pdfmetrics.stringWidth(trial,font,size)>w:
                txt(x,t,line_text,size,color,bold);t+=leading;line_text=word
            else:
                line_text=trial
        if line_text:
            txt(x,t,line_text,size,color,bold);t+=leading
    return t


def page(no,title,sub):
    txt(L,33,"PROJECT 6    /    STEP 4",10,blue,True)
    txt(R,33,"대표 조건 레이아웃 검토용" if PREVIEW else "B. 모델 개선   |   Research",9,muted,align="r")
    rule(L,R,43,navy,1.1)
    txt(L,80,title,24,ink,True)
    txt(L,103,sub,10,muted)
    rule(L,R,548)
    txt(L,565,"CIFAR-10 · SVHN     |     seed 21 · 42     |     S1 · S2",8,muted)
    txt(R,565,f"{no} / 8",8,muted,align="r")


def section(t,s):
    txt(L,t,s,12,navy,True)


def table(t,cols,data,widths,*,left=(0,),high=(),row_height=22,size=9.0):
    total=sum(widths); widths=[v*(R-L)/total for v in widths]
    hh=25
    rect(L,t,R-L,hh,navy)
    def cell(text,j,x,top,height,header,highlight):
        val=str(text)
        font="MGB" if header or (highlight and j==0) else "MG"
        fs=size+.1 if header else size
        while pdfmetrics.stringWidth(val,font,fs)>widths[j]-9 and fs>5.8: fs-=.15
        if pdfmetrics.stringWidth(val,font,fs)>widths[j]-6: raise ValueError(f"table overflow: {val}")
        side="l" if j in left else "r"
        pos=x+5 if side=="l" else x+widths[j]-5
        txt(pos,top+(height+fs*.75)/2,val,fs,"#FFFFFF" if header else ink,font=="MGB",side)
    x=L
    for j,col in enumerate(cols):
        cell(col,j,x,t,hh,True,False);x+=widths[j]
    t+=hh
    for i,row in enumerate(data):
        is_high=i in high
        if is_high or i%2==1: rect(L,t,R-L,row_height,"#E4F1EC" if is_high else "#F2F6F9")
        x=L
        for j,v in enumerate(row):
            cell(v,j,x,t,row_height,False,is_high);x+=widths[j]
        rule(L,R,t+row_height);t+=row_height
    return t


def end(): cv.showPage()


# 1. Decision and independent comparisons across the complete matrix.
page(1,"CNN 모델 개선 다섯 항목 비교","고정한 B1과 다섯 후보를 같은 데이터에서 비교했습니다. 아래 삭제 결과는 기본 미세조정 M2, CNN 단독, 기본 Reference(R_early / R_late) 기준입니다.")
pa=one("A",조건=pilot,후보=base); pw=one("A",조건=pilot,후보=win)
rect(L,119,R-L,51,light)
txt(L+12,140,f"대표 조건에서 선택한 B2는 {win}입니다.",13,green,True)
txt(L+12,158,f"CIFAR-10 · seed 21 · S1의 Validation 정확도는 B1 {perc(pa['Val Acc'])}%에서 {perc(pw['Val Acc'])}%로 바뀌었습니다. 후보 결정 후 전체 조건의 삭제 결과를 집계했습니다.",9.7)
section(197,"기본 CNN과 삭제 후 성능")
btest=mean("B","Test Acc",**m2(base)); bgap=mean("B","Forget Gap",**m2(base))
summary=[]
for k in names:
    g=m2(k)
    summary.append([k,perc(mean("A","Val Acc",후보=k)),num(mean("A","Base 학습(초)",후보=k),2),
         perc(mean("B","Test Acc",**g)),sign(100*(mean("B","Test Acc",**g)-btest)),
         num(mean("B","Forget Gap",**g),4),sign(mean("B","Forget Gap",**g)-bgap,4),num(mean("B","MIA AUC",**g),4)])
t=table(209,["후보","Base Val (%)","Base 학습(초)","M2 Test (%)","B1 대비(pp)","Forget Gap","B1 대비 ΔGap","MIA AUC"],
        summary,[125,85,94,90,90,90,100,74],high=[names.index(win)],row_height=24)
t=paragraph("Base는 8개 조건, M2는 Early/Late를 포함한 16건의 단순 평균입니다. pp는 퍼센트포인트입니다. Forget Gap은 작을수록, MIA AUC는 0.5에 가까울수록 좋습니다.",t+21,size=9.3,leading=14)
improve=mean("B","Test Acc",**m2(win))-btest
delta=mean("B","Forget Gap",**m2(win))-bgap
section(t+13,"다섯 후보의 결과 해석")
t=paragraph(f"{win}의 M2 Public Test 정확도는 B1 대비 {sign(improve*100)}pp, Forget Gap은 {sign(delta,4)}였습니다.",t+34,size=10,leading=15)
validations=rows("A",후보=win)
val_wins=sum(r["Val Acc"]>one("A",조건=r["조건"],후보=base)["Val Acc"] for r in validations)
m2_rows=rows("B",**m2(win))
test_wins=sum(r["Test Δ(pp)"]>1e-10 for r in m2_rows)
gap_wins=sum(r["Forget Gap Δ"] < -1e-10 for r in m2_rows)
t=paragraph(f"B1보다 Base Validation 정확도가 높은 조건은 {val_wins}/{len(validations)}개였습니다. M2의 대응 이력 {len(m2_rows)}건 중 Test 정확도가 오른 이력은 {test_wins}건, Forget Gap이 줄어든 이력은 {gap_wins}건이었습니다.",t+2,size=9.3,leading=14,color=muted)
if not PREVIEW:
    wd,lr=m2("Regularization"),m2("학습률 조정")
    paragraph(f"가중치 감쇠의 Test 변화는 {sign(mean('B','Test Δ(pp)',**wd))}pp, Gap 변화는 {sign(mean('B','Forget Gap Δ',**wd),4)}였습니다. 학습률을 절반으로 낮추자 평균 Forget Gap은 {num(mean('B','Forget Gap',**lr),4)}로 가장 작았고 Test 정확도는 {sign(mean('B','Test Δ(pp)',**lr))}pp 변했습니다.",t+2,size=9.3,leading=14)
end()

# 2. The guide's training record, plus actual per-epoch validation curves.
page(2,"표 A. CNN 학습 기록","대표 조건의 여섯 모델입니다. Base Test Acc는 추가 학습 전에 저장한 CNN의 Public Test 정확도입니다.")
data=[]
for name in names:
    r=one("A",후보=name,조건=pilot)
    data.append([name,perc(r["Train Acc"]),perc(r["Val Acc"]),num(r["Val Loss"]),perc(r["Base Test Acc"]),
                 num(r["Base 학습(초)"],2),f"{r['선택 에포크']} / {r['실행 에포크']}",f"{r['파라미터 수']:,}",
                 num(r["체크포인트(MB)"],2),r["선택 여부"]])
t=table(122,["후보","Train (%)","Val (%)","Val Loss","Test (%)","학습(초)","선택/실행 에포크","파라미터 수","MB","선택 여부"],
        data,[110,66,62,65,62,60,110,100,48,68],high=[names.index(win)],row_height=22)
section(t+27,"대표 조건 학습 곡선")
chart_top=t+47;x0,x1=L+34,L+325;y0,y1=chart_top+111,chart_top
series=[]
for n,color in ((base,muted),(win,green)):
    aa=rows("epochs",후보=n,조건=pilot)
    for field,dash in (("Val Acc",False),("Train Acc",True)):
        series.append((n,field,color,dash,[r[field] for r in aa]))
miny=min(min(z[-1]) for z in series);maxy=max(max(z[-1]) for z in series)
lo=int(miny*10)/10;hi=min(1,(int(maxy*10)+1)/10)
for i in range(4):
    frac=i/3;ty=y0-frac*(y0-y1);rule(x0,x1,ty);txt(x0-5,ty+3,f"{(lo+frac*(hi-lo))*100:.0f}%",8,muted,align="r")
for i in range(5):txt(x0+(x1-x0)*i/4,y0+15,f"{i+1}",8,muted,align="c")
for _,_,color,dash,values in series:
    cv.setStrokeColor(HexColor(color));cv.setLineWidth(1.5);cv.setDash([3,3] if dash else [])
    pts=[(x0+(x1-x0)*i/4,H-(y0-(v-lo)/(hi-lo)*(y0-y1))) for i,v in enumerate(values)]
    for a,b in zip(pts,pts[1:]):cv.line(*a,*b)
    cv.setDash([])
txt(x0,y0+31,f"회색  {base}     녹색  {win}     실선  Val     점선  Train",8,muted)
t2=paragraph(f"대표 조건의 Train−Val 차이는 B1 {pa['Train-Val 차이(pp)']:.2f}pp, {win} {pw['Train-Val 차이(pp)']:.2f}pp입니다. 두 지표가 함께 오르는지, 차이가 계속 벌어지는지 에포크별로 확인할 수 있습니다.",chart_top+10,L+365,R-L-365,10)
t2=paragraph(f"선택된 Base 모델 ID\n{pw['Base 모델 ID']}\n분할 {pw['분할 ID']}  /  삭제 요청 {pw['삭제 요청 ID']}",t2+12,L+365,R-L-365,8.6,15,muted)
paragraph("전체 기록표 A에는 48개 Base 모델의 ID, 설정, 체크포인트 해시와 학습 시간이 있습니다. 학습 중단 후보의 비용은 복원한 에포크 이후 실제로 수행한 확인 에포크까지 포함합니다.",506,size=9.3)
end()

# 3-4. Guide table B with both prediction kinds separately.
for no,kind in ((3,"CNN"),(4,"결합")):
    desc="CNN 단독" if kind=="CNN" else "결합 (CNN 0.8 + Memory 0.2)"
    page(no,f"표 B. 삭제 방법별 결과 · {kind}",f"대표 조건 | {desc} | 분류 정확도는 %, Loss는 교차엔트로피, Gap은 예측 분포 거리입니다. F / R / T는 Forget / Retain / Public Test 순입니다.")
    data=[]
    for name in (base,win):
        for h in ("Early","Late"):
            for method in ("M0","M1","M2","M3"):
                r=one("B",조건=pilot,후보=name,시점=h,방법=method,**{"예측 기준":kind,"Reference 정책":"paired_original"})
                data.append([name,h,method,*[f"{r[g+' Acc']*100:.1f}" for g in ("Forget","Retain","Test")],
                             *[num(r[g+" Loss"],2) for g in ("Forget","Retain","Test")],
                             *[num(r[g+" Gap"],3) for g in ("Forget","Retain","Test")],
                             "—" if r["Gap 감소(M0 대비)"] is None else sign(r["Gap 감소(M0 대비)"],3),
                             num(r["MIA AUC"],3)])
    t=table(122,["모델","시점","방법","Acc F","Acc R","Acc T","Loss F","Loss R","Loss T","Gap F","Gap R","Gap T","Gap 감소 F","MIA AUC"],
            data,[86,50,49,49,49,49,52,52,52,52,52,52,74,70],left=(0,1,2),row_height=18,size=8.7)
    w=one("B",조건=pilot,후보=win,시점="Late",방법="M2",**{"예측 기준":kind,"Reference 정책":"paired_original"})
    txt(L,t+22,f"{win} · Late · M2의 Forget Gap 감소는 {sign(w['Gap 감소(M0 대비)'],4)}입니다. 양수면 M0보다 Reference에 가까워졌고, 음수면 멀어졌습니다.",9.4,navy,True)
    paragraph(("M1은 Memory Bank의 Episode만 삭제합니다. CNN 단독에서는 같은 이력의 M0와 정확도·예측이 같습니다. M3는 Rollback 후 대응 Reference의 예측과 일치하는지 확인했습니다."
               if kind=="CNN" else "결합 확률의 MIA는 팀 기본 CNN MIA와 같은 표본·점수 정의를 쓴 보조 기록입니다. 두 Reference 정책, 방법별 시간·용량, 실험 ID와 나머지 후보는 전체 기록표 B에 있습니다."),t+45,size=9.4)
    end()

# 5. Costs rather than conflating training, deletion and evaluation.
page(5,"표 B-2. 계산 비용과 복원 검증","대표 조건 한 건당 소요된 시간입니다. Base, Original, Reference, 메모리 처리, 예측과 지표 계산을 따로 집계했습니다.")
data=[]
for name in names:
    r=one("B-2",후보=name,조건=pilot)
    data.append([name,num(r["Base 학습(초)"],2),num(r["Early 학습(초)"]+r["Late 학습(초)"],2),
                 num(r["R_early 학습(초)"]+r["R_late 학습(초)"],2),num(r["Reference FT 작업(초)"],2),
                 num(r["Memory Bank 처리(초)"],2),num(r["예측(초)"],2),num(r["지표 계산(초)"],2),num(r["전체 체크포인트(MB)"],1)])
t=table(123,["후보","Base(초)","Original 학습","Reference 학습","Reference FT","Memory Bank","예측","지표 계산","체크포인트 MB"],
        data,[112,75,83,99,85,86,64,69,97],high=[names.index(win)],row_height=23)
section(t+27,f"{win}의 방법별 업데이트와 시간")
data=[]
for h in ("Early","Late"):
    row=[h]
    for m in ("M1","M2","M3"):
        r=one("B",조건=pilot,후보=win,시점=h,방법=m,**{"예측 기준":"CNN","Reference 정책":"paired_original"})
        row.extend([str(r["Grad Update"]),num(r["삭제 작업(초)"] if m=="M1" else r["FT·Replay(초)"],3)])
    row.append(f"{r['최대 확률차']:.1e}")
    data.append(row)
t=table(t+38,["시점","M1 업데이트","M1 작업(초)","M2 업데이트","M2 FT(초)","M3 업데이트","M3 Replay(초)","M3 최대 확률차"],
        data,[65,90,86,102,79,108,120,111],row_height=23)
txt(L,t+24,"장비   NVIDIA GeForce RTX 5070 Ti",10,navy,True)
paragraph("M2와 M3의 FT·Replay는 모델 업데이트 구간입니다. M1 작업은 모델 업데이트 없이 수행한 삭제 작업입니다. Memory Bank 열에는 Base 생성 및 삭제·Reference 작업 중의 메모리 처리가 포함되어 있어 시간 열 전체를 합산하면 일부가 중복됩니다. 용량은 전체 모델 체크포인트의 합이며 1 MB = 1,000,000 bytes입니다.",t+44,size=9.5)
end()

# 6. Class accuracy (CIFAR and SVHN).
page(6,"표 C. 클래스별 Public Test 정확도","대표 시드 21·S1의 기본 CNN 및 선택 모델입니다. CNN 단독 예측을 표시했고, 전체 기록표 C에는 결합 예측과 다른 후보·조건도 있습니다.")
data=[]
profiles = [pilot] if PREVIEW else [pilot,"svhn_seed21_S1"]
for p in profiles:
    for name in (base,win):
        for h in ("Early","Late"):
            for m in ("M0","M2"):
                r=one("C",조건=p,후보=name,시점=h,방법=m,**{"예측 기준":"CNN"})
                data.append([r["데이터셋"],name,h,m,*[f"{100*r[str(i)]:.1f}" for i in range(10)],f"{100*r['매크로 평균']:.1f}"])
t=table(121,["데이터셋","모델","시점","방법",*[str(i) for i in range(10)],"평균 (%)"],data,
        [65,95,52,49,*([44]*10),66],left=(0,1,2,3),row_height=18.0,size=8.6)
paragraph("CIFAR-10 클래스는 0 비행기, 1 자동차, 2 새, 3 고양이, 4 사슴, 5 개, 6 개구리, 7 말, 8 배, 9 트럭입니다. SVHN의 0~9는 숫자입니다.",t+22,size=9.5)
c0=one("C",조건=pilot,후보=base,시점="Late",방법="M2",**{"예측 기준":"CNN"})
c1=one("C",조건=pilot,후보=win,시점="Late",방법="M2",**{"예측 기준":"CNN"})
changes=[100*(c1[str(i)]-c0[str(i)]) for i in range(10)]
best=max(range(10),key=changes.__getitem__); worst=min(range(10),key=changes.__getitem__)
paragraph(f"CIFAR-10 · Late · M2에서 {win}의 정확도 변화폭은 클래스 {best}에서 {sign(changes[best])}pp, 클래스 {worst}에서 {sign(changes[worst])}pp였습니다. 두 값은 같은 클래스의 B1 대비 차이입니다.",t+45,size=9.5,color=navy,bold=True)
if not PREVIEW:
    s1=m2("데이터 증강",조건=pilot)
    s2=m2("데이터 증강",조건="cifar10_seed21_S2")
    paragraph(f"CIFAR-10 시드 21에서 증강의 M2 Forget Gap 변화는 클래스별 50장을 지우는 S1에서 {sign(mean('B','Forget Gap Δ',**s1),4)}, 클래스 3의 500장을 지우는 S2에서 {sign(mean('B','Forget Gap Δ',**s2),4)}였습니다. 두 값은 Early/Late 평균의 B1 대비 차이입니다.",t+71,size=9.1)
end()

# 7. Candidate settings and measured dataset/history-specific evidence.
page(7,"항목별 변경과 데이터셋별 효과","모든 후보는 B1에서 해당 항목 하나만 바꿨습니다. 각 모델에 같은 Early/Late 배치 일정과 기본 미세조정을 적용했습니다.")
settings={"B1 기본":"Conv 32→64, Adam 0.001, 증강 없음, 5에포크",
          "채널 확대":"Conv 32→64에서 64→128로 확대, 특징 128차원 유지",
          "학습률 조정":"Adam 유지, Base 학습률 0.001에서 0.0005로 변경",
          "Regularization":"Base Adam weight decay를 0에서 0.0001로 변경",
          "데이터 증강":"반사 패딩 4px·32×32 자르기, CIFAR-10만 50% 좌우 반전",
          "학습 중단":"최대 5에포크, Val Loss 1회 비개선 시 중단·최저 Loss 복원"}
data=[]
for name in names:
    rec=[name,settings[name]]
    for d in ("CIFAR-10","SVHN"):
        if PREVIEW and d=="SVHN":rec.extend(["—","—"]);continue
        rec.extend([sign(100*(mean("B","Test Acc",**m2(name,데이터셋=d))-mean("B","Test Acc",**m2(base,데이터셋=d)))),
                    sign(mean("B","Forget Gap",**m2(name,데이터셋=d))-mean("B","Forget Gap",**m2(base,데이터셋=d)),4)])
    data.append(rec)
t=table(125,["후보","B1 대비 Base 변경","CIFAR ΔTest(pp)","CIFAR ΔGap","SVHN ΔTest(pp)","SVHN ΔGap"],
        data,[95,297,99,80,103,87],left=(0,1),high=[names.index(win)],row_height=23,size=8.6)
section(t+25,"학습 이력에 따른 차이")
data=[]
for name in names:
    g={"후보":name,"예측 기준":"CNN","Reference 정책":"paired_original"}
    data.append([name,*[num(mean("B","Forget Gap",**g,방법="M0",시점=h),4) for h in ("Early","Late")],
               *[num(mean("B","Forget Gap",**g,방법="M2",시점=h),4) for h in ("Early","Late")],
               *[sign(mean("B","Gap 감소(M0 대비)",**g,방법="M2",시점=h),4) for h in ("Early","Late")]])
t=table(t+35,["후보","M0 Early Gap F","M0 Late Gap F","M2 Early Gap F","M2 Late Gap F","Early Gap 감소","Late Gap 감소"],
        data,[115,113,113,113,113,104,99],row_height=17.5,size=8.7)
st=rows("A",후보="학습 중단")
if st:
    stopped=sum(r["실행 에포크"]<5 for r in st); restored=sum(r["선택 에포크"]<r["실행 에포크"] for r in st)
    same=sum(r["B1과 가중치 동일(중단 후보)"] for r in st)
    t=paragraph(f"조기 종료가 5에포크 전에 작동한 조건은 {stopped}/{len(st)}개, 이전 에포크를 복원한 조건은 {restored}/{len(st)}개였습니다. 나머지 {same}개 조건의 최종 가중치는 B1과 정확히 같았습니다.",t+19,size=9)
g0={"방법":"M0","예측 기준":"CNN","Reference 정책":"paired_original"}
paragraph(f"삭제 전(M0)에 B1에서 {win}로 바꾸면 평균 Forget 정확도는 {perc(mean('B','Forget Acc',후보=base,**g0))}% → {perc(mean('B','Forget Acc',후보=win,**g0))}%, MIA AUC는 {num(mean('B','MIA AUC',후보=base,**g0),4)} → {num(mean('B','MIA AUC',후보=win,**g0),4)}였습니다. 표 B의 Reference Forget Acc와 함께 해석할 수 있습니다.",t+4,size=9)
end()

# 8. Reading the guide, sources, provenance, boundaries of the conclusion.
page(8,"팀 화면에서 결과를 읽는 순서","표의 ID는 로컬 research 산출물에 기록한 값입니다. 아래 경로는 팀원이 해당 모델과 실험을 웹에 등록한 뒤 확인할 화면입니다.")
section(136,"1   준비 · 같은 실험 쌍 찾기")
t=paragraph(f"홈의 데이터 분할·삭제 요청 화면에서 분할 ID와 삭제 요청 ID를 맞춥니다. 대표 조건은 {pw['분할 ID']} / {pw['삭제 요청 ID']}입니다. 전체 기록표에서는 조건·시드·시나리오로 같은 조합을 찾을 수 있습니다.",159)
section(t+15,"2   /improve ①② · Base 학습 비교")
t=paragraph("표 A에서 바꾼 항목과 선택 에포크의 Val Acc·Val Loss를 보고, 에포크별 학습 탭에서 Train/Validation 추이를 봅니다. 대표 조건에서 판단한 선택을 먼저 고정한 후 Public Test를 보고했습니다. 증강은 Base 학습 이미지에만 적용했습니다.",t+38)
section(t+15,"3   /experiments ②③ · 삭제 전후 비교")
t=paragraph("표 B에서 시점·방법·예측 기준·Reference 정책을 먼저 맞춥니다. M0는 삭제 전 모델, M1은 메모리 삭제, M2는 메모리 삭제 뒤 Retain 50스텝 학습, M3는 이전 체크포인트 복원과 재학습입니다. 같은 Reference에 대해 M0 Gap에서 삭제 후 Gap을 빼면 Gap 감소입니다.",t+38)
section(t+15,"4   /improve ③ · 정확도와 비용 함께 비교")
t=paragraph("표 B의 M2 Test·Retain 정확도와 Forget Gap·MIA를 표 B-2의 학습·평가 비용과 함께 봅니다. M2 보조 평가는 같은 FT를 받은 Reference와의 비교입니다. 두 정책의 Gap을 서로 빼지 않습니다. 표 C에는 클래스별 개선과 악화가 모두 남아 있습니다.",t+38)
rule(L,R,t+3)
t=paragraph("근거  Project 6 §7–10, §11 Step 4 (11–13쪽) · 팀 공통 개발 규격 v1.1 §04, §06 · 팀원 실험 가이드 10–12쪽 및 표 A/B/B-2/C (17–20쪽). 측정값은 로컬 CUDA research 체크포인트·샘플별 예측·평가 로그에서 집계했습니다.",t+23,size=9.2,color=muted)
paragraph(f"기존 B1·weight decay의 파일 해시와 검증 기록을 대조하고 네 후보를 새로 학습했습니다. 각 항목의 설정 한 가지를 시드 2개에서 비교했습니다. 기존 B3는 weight decay CNN을 미세조정한 결과입니다. 이 보고서에서 선택한 {win}의 미세조정 효과는 별도 비교가 필요합니다.",t+3,size=9.2,color=muted)
end()
cv.save()
print(dest)
