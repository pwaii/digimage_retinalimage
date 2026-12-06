# แผนงาน: Preprocessing + Zero-shot CLIP (รันบน Kaggle)

ส่วนหนึ่งของโปรเจกต์ *Diabetic Retinopathy Severity Grading from Retinal Image* (APTOS 2019)

---

## Phase 0 — ตั้งค่า Kaggle
- [ ] เข้า https://www.kaggle.com/competitions/aptos2019-blindness-detection แล้วกด **Join Competition** และยอมรับกฎ
- [ ] ยืนยันเบอร์โทรใน Kaggle Settings (ถ้าไม่ยืนยันจะเปิด Internet และ GPU ไม่ได้)
- [ ] สร้าง Notebook ใหม่แล้วตั้งค่าดังนี้
  - **Add Input** → `aptos2019-blindness-detection` (จะอยู่ที่ `/kaggle/input/aptos2019-blindness-detection/`)
  - **Accelerator** → GPU T4 x2 หรือ P100 (สำหรับ CLIP)
  - **Internet** → On (เพื่อดาวน์โหลดน้ำหนักโมเดล CLIP จาก HuggingFace)
- [ ] (แนะนำ) ผูก Notebook กับ GitHub repo นี้ผ่าน File → *Link to GitHub* เพื่อ sync โค้ด

## Phase 1 — Data split (ใช้ร่วมกันทั้งทีม)
Notebook: `00_make_splits.ipynb`
- [ ] โหลด `train.csv` (3,662 รูป มี label 0–4) ส่วน test ของ Kaggle ไม่มี label จึงไม่ใช้
- [ ] แบ่งแบบ stratified train/val/test = 70/15/15 ด้วย `random_state=42`
- [ ] เซฟเป็น `splits.csv` (คอลัมน์ `id_code, diagnosis, split`) แล้ว commit ลง repo
- [ ] แจ้งทีมให้ทุกคน (SVM / ResNet / ResNet+preprocess / CLIP) ใช้ไฟล์นี้ไฟล์เดียว
- [ ] พล็อตการกระจายของ class เพื่อแสดงว่าข้อมูลไม่สมดุล (ใช้เป็นรูปในรายงาน)

## Phase 2 — Preprocessing pipeline
ไฟล์: `src/preprocess.py` / Notebook: `01_preprocess.ipynb`
- [ ] `crop_black_border(img, tol=7)`: grayscale → threshold → bounding box ของวงตา
- [ ] `circle_crop(img)` (ไม่บังคับ): ตัดเป็นวงกลมเพื่อลบขอบที่เหลือ
- [ ] `ben_graham(img, sigma=10)`: `4*img - 4*GaussianBlur(img) + 128` แก้ปัญหาแสงไม่สม่ำเสมอ
- [ ] `apply_clahe(img, clip=2.0, grid=8)`: ใช้ CLAHE กับช่อง L ใน LAB
- [ ] `preprocess(img, size=224, crop=True, ben=True, clahe=True)`: มี flag เปิด/ปิดแต่ละขั้นสำหรับทำ ablation
- [ ] preprocess ทุกรูปไว้ล่วงหน้าแล้วเซฟลง `/kaggle/working/`
  - `raw_224/`: crop + resize อย่างเดียว
  - `prep_224/`: ใช้ pipeline เต็ม
- [ ] **Save Version** → เอา output ไปสร้างเป็น **Kaggle Dataset** แล้วแชร์ให้ทีม (เพื่อน ResNet+preprocess ใช้ต่อได้ทันที)
- [ ] ทำรูปสำหรับรายงาน: grid แสดง original → crop → Ben Graham → CLAHE โดยมีตัวอย่างทุก grade 0–4

## Phase 3 — Zero-shot CLIP
Notebook: `02_clip_zeroshot.ipynb`
- [ ] โหลดโมเดล `openai/clip-vit-base-patch32` (ถ้ามีเวลาลอง `clip-vit-large-patch14` ด้วย)
- [ ] ออกแบบ prompt 5 class:
  - 0: "a retinal fundus photograph with no diabetic retinopathy"
  - 1: "... with mild non-proliferative diabetic retinopathy"
  - 2: "... with moderate non-proliferative diabetic retinopathy"
  - 3: "... with severe non-proliferative diabetic retinopathy"
  - 4: "... with proliferative diabetic retinopathy"
- [ ] ทำ prompt ensemble: เขียนหลาย template ต่อ class แล้วเฉลี่ย text embedding
- [ ] รันบน **test split** (จาก `splits.csv`) สำหรับทุกการทดลองด้านล่าง

| การทดลอง | Input |
|---|---|
| A | raw (crop + resize) |
| B | crop + Ben Graham |
| C | crop + CLAHE |
| D | pipeline เต็ม |

- [ ] (เสริม) BiomedCLIP เพื่อเทียบกับ CLIP ทั่วไป
- [ ] (เสริม) binary zero-shot: No DR vs DR
- [ ] (เสริม) linear probe บน CLIP image features (ไม่นับเป็น zero-shot แต่ช่วยอธิบายผล)

## Phase 4 — Evaluation
ไฟล์: `src/metrics.py` (ใช้ร่วมกับทีม)
- [ ] `evaluate(y_true, y_pred)` → accuracy, macro-F1, QWK (`cohen_kappa_score(weights="quadratic")`)
- [ ] confusion matrix (heatmap) ของทุกการทดลอง
- [ ] ทำตารางสรุปผลการทดลอง A–D

## Phase 5 — Analysis และรายงาน
- [ ] CLIP มีอคติทายไปทาง class ไหน (ดูจาก confusion matrix)
- [ ] preprocessing ช่วยหรือทำให้ CLIP แย่ลง เพราะอะไร (รูปหลัง Ben Graham อยู่นอก distribution ที่ CLIP เคยเห็นตอนเทรน)
- [ ] prompt sensitivity: เปลี่ยน prompt แล้วผลเปลี่ยนมากแค่ไหน
- [ ] ตัวอย่างรูปที่ทายถูกและทายผิด
- [ ] เขียนส่วนในรายงาน: Method (preprocessing + prompt), Results (ตาราง + CM), Discussion (เทียบกับวิธีที่ต้องเทรน)

---

## โครงสร้าง repo
```
splits.csv
src/
  preprocess.py
  metrics.py
notebooks/
  00_make_splits.ipynb
  01_preprocess.ipynb
  02_clip_zeroshot.ipynb
figures/            # รูปสำหรับรายงาน
```
> ห้าม commit รูปภาพลง git ให้แชร์ผ่าน Kaggle Dataset แทน

## สิ่งที่ส่งต่อให้ทีม
1. `splits.csv` (ส่งก่อนเพื่อนเริ่มเทรน)
2. `src/preprocess.py` + Kaggle Dataset ที่เก็บรูป preprocessed
3. `src/metrics.py`
