# Residual Growth · BoxNet

**Results pending.** ยังไม่มีผลการทดลองจริง ตัวอย่างที่ใช้ในชุดทดสอบสร้างขึ้นเพื่อเช็กโค้ดเท่านั้น

โปรเจกต์นี้ทดสอบว่า การแยกโจทย์ตามวิธีที่โมเดลพลาดช่วยเลือกข้อมูลสอนและรวม LoRA ได้ดีแค่ไหน เราใช้ตัวจำลอง BoxNet ตรวจแผนในข้อความที่โมเดลสร้าง และใช้ GSM8K วัดผลของการใส่เฉลยผิดกับการรักษาความสามารถด้านคณิตศาสตร์

| กลุ่ม | เงื่อนไขสำหรับ 8 ตัวอย่างต่อโจทย์ เรียงตามลำดับ | การนำไปใช้ |
|---|---|---|
| solved | คำตอบสุดท้ายถูกอย่างน้อย 7 ครั้ง | ตรวจผลกระทบต่อข้อที่เคยทำได้ |
| nearly | พบแผนถูกแล้วเสียไปอย่างน้อย 2 ครั้ง | A ฝึกหยุดและตอบหลังแผนถูก |
| sometimes | ตอบถูกอย่างน้อย 1 ครั้ง | B ฝึกจากคำตอบที่ถูกและสั้น |
| unclear | พบแผนถูกแล้วเสียไป 1 ครั้ง โดยไม่เคยตอบถูก | เว้นไว้ |
| never | ไม่พบคำตอบที่ถูก | ตัดออกจากชุดฝึก |

Random สุ่มคำตอบถูกสำหรับงบ token รวมเท่ากับ A และ B ส่วนวิธีรวมมี weighted soup แบบ PEFT `cat`, router เลือกหนึ่งโมเดลต่อโจทย์, distillation จากครู A/B และ sequential residual ที่วัดข้อผิดพลาดใหม่หลังรวม A

## เริ่มทดสอบบน CPU

ใช้ Python 3.12 หรือ 3.13 จากโฟลเดอร์รากของ repo บน Windows ใช้คำสั่งต่อไปนี้

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rg.run status
```

ชุดทดสอบหลักทำงานออฟไลน์หลังติดตั้งแพ็กเกจ ใช้ `boxnet.solve` และแผนที่ทำให้ผิดเพื่อจำลอง S0–S13 ในโฟลเดอร์ชั่วคราว อีกชุดหยุดโปรเซส rollout แล้วรันต่อด้วยตัวจำลอง vLLM การทดสอบโมเดลจิ๋วจะทำงานเมื่อมี Torch, Transformers, PEFT และ Accelerate โดยสร้าง Qwen3 น้ำหนักสุ่มในเครื่อง

## รันจริงบน GPU

ใช้ Linux หรือ WSL2, Python 3.12 x86-64 และ NVIDIA GPU ที่รองรับ bfloat16 เป้าหมายคือ RTX 3060 12 GB รันครั้งละหนึ่งงาน ตรวจด้วย `nvidia-smi` และให้มีพื้นที่ว่างบนไดรฟ์ที่รันอย่างน้อย 40 GB **หลัง** ติดตั้งแพ็กเกจ เก็บโฟลเดอร์งานและ cache ไว้บนดิสก์ที่มีพื้นที่เพียงพอ

```bash
git clone https://github.com/Khawpuneiei/Residual_BoxNet.git
cd Residual_BoxNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.lock
python -m pip check
export HF_HOME="$PWD/.cache/huggingface"
python -m rg.run next
python -m rg.run S0
python -m rg.run S1
python -m rg.run next
```

รันทีละคำสั่ง เมื่อ S0 และ S1 ผ่านจริง คำสั่งสุดท้ายจะพิมพ์ `python -m rg.run S2` เมื่อพบข้อผิดพลาดให้หยุดดู [คู่มือรันและส่งต่อ](RUNBOOK.md) ก่อน ระบบจะดาวน์โหลด GSM8K และโมเดล Hugging Face เมื่อถึงขั้นที่ต้องใช้

`requirements.lock` มาจากการ resolve แพ็กเกจข้ามแพลตฟอร์มสำหรับ Linux x86-64 ด้วย uv คำสั่งสร้างอยู่หัวไฟล์ การทดสอบบน CPU ไม่ได้ยืนยันความเข้ากันได้ของชุด GPU ทั้งหมด ให้ใช้ S0 และ S1 ตรวจบนเครื่องจริง

## ข้อตกลงในการวัดผล

| สมมติฐาน | เกณฑ์ที่กำหนดล่วงหน้า |
|---|---|
| H1 | ขอบบน 95% ของสัดส่วนเฉลยผิดที่วิธี trace เลือก ต่ำกว่าขอบล่างของ high_loss |
| H2 | ขอบบน 95% ของอัตราส่วน tokens per correct ของ A ต่อ base ต่ำกว่า 1 และ accuracy ลดลงไม่เกิน 5 จุดเปอร์เซ็นต์ |
| H3 | ขอบล่าง 95% ของผลต่าง accuracy ระหว่าง Soup กับ Random สูงกว่า 0 |
| H4 | เปรียบเทียบ Router และ Soup เชิงสำรวจ ทั้ง accuracy และจำนวนข้อที่เสียไป |

H1 จำลองตำแหน่งของเฉลยผิดซ้ำในโจทย์ชุดเดิม ช่วงที่รายงานจึงไม่รวมความไม่แน่นอนจากการสุ่มโจทย์ ส่วน H2–H3 ใช้ paired bootstrap ที่ระดับโจทย์ ผลที่ไม่เห็นความต่างยังสรุปว่าทั้งสองวิธีเท่ากันไม่ได้

## แผนที่โค้ด

| ส่วน | ไฟล์ |
|---|---|
| คำสั่ง สถานะ การตัดสินใจ | [run](rg/run.py), [stages](rg/stages.py), [workflow](rg/workflow.py), [gates](rg/gates.py), [schedule](rg/schedule.py) |
| สร้างโจทย์และตรวจ trace | [data](rg/data.py), [boxnet](rg/boxnet.py), [gsm8k](rg/gsm8k.py), [label](rg/label.py), [relabel](rg/relabel.py), [audit](rg/audit.py) |
| ข้อมูลเทรนและโมเดล | [sftdata](rg/sftdata.py), [training](rg/training.py), [backend](rg/backend.py), [scripts](scripts), [router](rg/router.py) |
| การวัดผล | [losses](rg/losses.py), [planted](rg/planted.py), [stats](rg/stats.py), [metrics](rg/metrics.py), [probe](rg/probe.py), [report](rg/report.py) |

`data/`, `runs/`, caches และน้ำหนักโมเดลถูกแยกจาก Git ผลลัพธ์หลักอยู่ที่ `runs/REPORT.md` และ `runs/results.json` หลัง S13

## ที่มา

กติกา BoxNet อ้างอิง [SymBench / CodeSteer](https://arxiv.org/abs/2502.04350) และ [R1-Code-Interpreter](https://arxiv.org/abs/2505.21668) โค้ดสร้างและตรวจโจทย์อยู่ใน repo นี้ ส่วนข้อมูลเลขมาจาก [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k) และโมเดลเริ่มต้นคือ [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)

งานที่เกี่ยวข้องกับโจทย์วิจัยได้แก่ [BoostLoRA](https://arxiv.org/abs/2604.27308) สำหรับการฝึกส่วนที่ยังพลาด, [ROM](https://arxiv.org/abs/2603.22016) และ [Self-Braking Tuning](https://arxiv.org/abs/2505.14604) สำหรับจังหวะการหยุด และ [RHO-LOSS](https://arxiv.org/abs/2206.07137) สำหรับการเลือกตัวอย่าง
