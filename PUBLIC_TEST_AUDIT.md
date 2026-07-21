# Public test audit: loi va bat thuong van ban

> PUBLIC TEST AUDIT ONLY: Tai lieu nay khong duoc dung de tao production rule,
> dictionary, candidate, pseudo-label, threshold hoac du lieu train/dev. Cac vi
> du cu the ben duoi chi duoc giu lai de truy vet va kiem tra schema/runtime.

Tai lieu nay tong hop cac loi/bat thuong van ban da phat hien khi ra soat 100 file `.txt` trong thu muc `input/`.

Muc dich:

- Lam backlog xu ly sau.
- Khong sua truc tiep du lieu goc khi chua co chien luoc offset.
- Ghi lai cac loi co the anh huong den span extraction, entity typing, assertion va candidate mapping.

Luu y quan trong: Neu can sua text dau vao, phai can nhac vi moi thay doi co the lam lech `position`. Pipeline nen uu tien doc `original_text` nguyen van va chi dung ban normalized noi bo kem offset mapping.

## 1. Loi tu dinh / thieu khoang trang

| File | Dong | Doan loi | Goi y xu ly |
|---|---:|---|---|
| `input/1.txt` | 36 | `atenololtrong` | `atenolol trong` |
| `input/1.txt` | 49 | `cam giackho` | `cam giac kho` |
| `input/14.txt` | 3 | `traikem` | `trai kem` |
| `input/28.txt` | 2 | `viviem tuy` | `vi viem tuy` |
| `input/50.txt` | 17 | `hien taiBenh nhan` | `hien tai. Benh nhan` |
| `input/62.txt` | 7 | `nhap vien:loet` | `nhap vien: loet` |
| `input/75.txt` | 33 | `nhip xoangnhip xoang` | tach/lap cum `nhip xoang` |
| `input/75.txt` | 34 | `v6chenh` | `v6 chenh` |
| `input/77.txt` | 2 | `tu tudo` | `tu tu do` |
| `input/82.txt` | 24 | `tien lietAnh ay` | `tien liet. Anh ay` |
| `input/84.txt` | 27 | `182bach cauvai` | `182 bach cau vai` |
| `input/85.txt` | 9 | `duong vatbiet hoa` | `duong vat biet hoa` |
| `input/88.txt` | 6 | `te baoB` | `te bao B` |
| `input/88.txt` | 19 | `Theo doiLoet` | `Theo doi loet` |
| `input/89.txt` | 10 | `vet mo o` / `vet moo` | kha nang la `vet mo` |
| `input/92.txt` | 6 | `bach cauNgay nay` | `bach cau. Ngay nay` |
| `input/94.txt` | 21 | `alevenhung` | kha nang la `aleve nhung` |
| `input/96.txt` | 9 | `vancozosynbactrim` | dinh nhieu ten khang sinh/thuoc |

## 2. Loi chinh ta / token sai

| File | Dong | Doan loi | Goi y xu ly |
|---|---:|---|---|
| `input/1.txt` | 15 | `vao viec` | gan chac la `vao vien` |
| `input/2.txt` | 10 | `ngay w` | token la / placeholder chua thay |
| `input/4.txt` | 2 | `tien su dung thuoc` | `tien su dung thuoc` hoac `tien su su dung thuoc` tuy ngu canh |
| `input/12.txt` | 2 | `U Sacoit` | kha nang la `Sarcoid` / `Sarcoidosis` |
| `input/17.txt` | 27 | `ket qua` viet sai dau (`qủa`) | `ket qua` |
| `input/19.txt` | 4 | `da phau thuat` bi sai dau (`dã`) | `da phau thuat` |
| `input/29.txt` | 10 | `bi tieu` bi sai thanh `bi tieu/tiếu` | kha nang la `bi tieu` |
| `input/92.txt` | 6 | `y thuc` bi sai thanh `y thuc/ý thúc` | `y thuc` |
| `input/100.txt` | 24 | `xeti nghiem` | `xet nghiem` |
| `input/100.txt` | 26 | `canx toan phani` | `canxi toan phan` |
| `input/100.txt` | 30 | `Laxis` | kha nang la `Lasix` |
| `input/100.txt` | 31 | `Natriclori` | kha nang la `Natri clorid` |

## 3. Loi lap tu / lap cum

| File | Dong | Doan loi |
|---|---:|---|
| `input/3.txt` | 120 | `binh thuongbinh thuongbinh thuongbinh thuong` |
| `input/16.txt` | 35 | `phu phu` |
| `input/16.txt` | 45 | `phu phu` |
| `input/21.txt` | 7 | `Su dung su dung thuoc la` |
| `input/37.txt` | 26 | `xet nghiem xet nghiem` |
| `input/38.txt` | 14 | `Tang tang can` |
| `input/40.txt` | 44 | `vetvet protein nieu` |
| `input/41.txt` | 55 | `Loet loet thuc quan` |
| `input/53.txt` | 10 | `Tien su benh benh hien tai` |
| `input/56.txt` | 5 | `Tien su benh benh hien tai` |
| `input/58.txt` | 19 | `chup chup ct` |
| `input/58.txt` | 47 | `chup chup ct` |
| `input/61.txt` | 9 | `dau dau du doi` |
| `input/64.txt` | 6 | `chup chup cat lop` |
| `input/64.txt` | 40 | `chup chup cat lop` |
| `input/66.txt` | 24 | `Ket qua xet nghiem xet nghiem` |
| `input/66.txt` | 33 | `chan doan hinh anh chan doan hinh anh` |
| `input/72.txt` | 9 | `tangtang` |
| `input/72.txt` | 12 | `khoi khoi u` |
| `input/72.txt` | 26 | `khoi khoi u` |
| `input/74.txt` | 8 | `Tien su benh benh hien tai` |
| `input/100.txt` | 13 | `xet nghiem xet nghiem ngoai tru` |

## 4. Loi dau cau / cau bi dinh

| File | Dong | Doan loi |
|---|---:|---|
| `input/4.txt` | 9 | `non oi.Ngoai ra` |
| `input/4.txt` | 11 | `nhu tren.Hien tai` |
| `input/4.txt` | 32 | `Xet nghiem:Xet nghiem` |
| `input/5.txt` | 34 | `thuc hien:Noi soi` |
| `input/8.txt` | 9 | `trai.Ton thuong` |
| `input/23.txt` | 4 | `ang huyet ap.Roi loan` va thieu chu `T` trong `Tang` |
| `input/23.txt` | 5 | `Dai thao duong.2.` |
| `input/23.txt` | 24 | `thoang qua.Mat` |
| `input/23.txt` | 25 | `thang bang.Gan` |
| `input/23.txt` | 32 | Nhieu cau chan doan hinh anh bi dinh sau dau `.` |
| `input/32.txt` | 25 | `Ho.Kho khe` |
| `input/32.txt` | 26 | Nhieu cau dinh: `gan day.Tien su... nhap vien.Tinh trang...` |
| `input/49.txt` | 9 | `am dao.Cam giac` |
| `input/49.txt` | 11 | `Tao bon.Kho am dao` |
| `input/50.txt` | 18 | `azithromycin.Benh nhan` |
| `input/50.txt` | 34 | `du doi.Kho khe` |
| `input/84.txt` | 11 | `mui.Nhieu` |
| `input/87.txt` | 7 | `ruou,hut can sa` |
| `input/96.txt` | 22 | `Can lam sang::` |

## 5. Placeholder / token bat thuong

| File | Dong | Doan bat thuong |
|---|---:|---|
| `input/9.txt` | 11 | `[Date]` |
| `input/9.txt` | 20 | `[Date]` |
| `input/47.txt` | 2 | `[Ngay]` |
| `input/47.txt` | 7 | `[Ten bac si]`, `[Ngay]` |
| `input/47.txt` | 14 | `[Ten cuoc hop]`, `[Ngay]` |
| `input/48.txt` | 11 | `[ngay bi thieu]` |
| `input/59.txt` | 3 | `[Date]` |
| `input/59.txt` | 11 | `[So]` |
| `input/59.txt` | 30 | `[Name]` |
| `input/70.txt` | 4 | Cau tron Anh-Viet: `taking 10 pills at a time` |

## 6. Format so / chi so lam sang kho parse

| File | Dong | Doan loi / bat thuong |
|---|---:|---|
| `input/1.txt` | 48 | `VS98.3 12987 56 18 99RA` |
| `input/16.txt` | 36 | `98.8 65 9360 20 95 2LNC` |
| `input/16.txt` | 37 | `98.6 70 10356 17 962LNC` |
| `input/27.txt` | 33 | `bp 13482 rr 14 spo2 100ra` |
| `input/66.txt` | 25 | `hct ... 8.126.3` |
| `input/74.txt` | 33 | `12x9x9cm` thieu khoang trang quanh don vi/kich thuoc |

## 7. Ghi chu xu ly sau

- Khong nen sua truc tiep file trong `input/` neu output yeu cau offset tren text goc.
- Nen tao module normalization noi bo, vi du `normalize_for_matching(text)`, va giu mapping offset neu normalization thay doi do dai.
- Khong dua truc tiep cac cap sua tu public test vao production. Neu can tach tu dinh, chi dung thuat toan tong quat va lexicon doc lap co provenance.
- Cac placeholder trong ngoac vuong nen duoc bo qua khi extract entity, tru khi nam trong span can thiet.
- Cac chi so song con/lab bi dinh nen co parser rieng de tach `BP`, `HR`, `RR`, `SpO2`, nhiet do, don vi.
- Cac loi lap tu chi duoc xu ly bang quy tac hinh thuc tong quat da co synthetic test, khong theo tung cum public cu the.
