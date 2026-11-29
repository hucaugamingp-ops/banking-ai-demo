Cach chay demo (Windows):
1) Cai Python 3.10+ (python.org), mo PowerShell/CMD trong thu muc nay (thu muc co app.py)
2) py -m pip install -r requirements.txt
3) py -m streamlit run app.py
Trinh duyet se tu mo o http://localhost:8501

Cau truc:
- app.py   : giao dien web (4 tab)
- sim.py   : tai khoan ngan hang gia lap + model ca nhan hoa (Isolation Forest hoc tu lich su cua chinh tai khoan)
- models/  : Random Forest + Isolation Forest train tren dataset ULB (dung cho RQ1)
- data/    : du lieu mau va ket qua danh gia

Neu gap loi "DLL load failed ... Application Control policy has blocked this file":
- Day la Windows (Smart App Control / chinh sach cua may) chan mot file cua scikit-learn, khong phai loi code.
- Ban nay da co compat.py tu dong bo qua phan bi chan (demo khong dung phan do). Chi can chay lai nhu binh thuong.
- Neu van bi chan o file khac: chay tren may khac (may da chay duoc truoc do), hoac tat Smart App Control:
  Windows Security > App & browser control > Smart App Control settings > Off (luu y: sau khi tat khong bat lai duoc).
