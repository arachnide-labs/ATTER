# ATTER v1.0.0: Spesifikasi Desain

> A quadruped spider robot. Named after "attercop", an old English word for spider.

| | |
|---|---|
| Organisasi | `arachnide-labs` |
| Versi | 1.0.0 (hemat budget) |
| Status | CAD robot lengkap selesai (file Fusion `ATTER_v1.0.0`). Model MuJoCo sudah berdiri stabil, belum berjalan. Belum ada pengukuran fisik |
| Tanggal | 24 Desember 2026 |
| CAD | Autodesk Fusion |
| Simulasi | MuJoCo |

Semua dimensi dan massa di dokumen ini adalah target awal. Angka bertanda **(est.)** adalah perkiraan yang harus diganti dengan hasil ukur atau hasil CAD.

## 1. Tujuan

ATTER v1.0.0 adalah robot berkaki empat yang murah, bisa dicetak 3D, dan bisa bergerak ke segala arah.

**Harus bisa**

- Maju, mundur, geser kiri, geser kanan, dan jalan diagonal
- Berputar di tempat
- Mengatur tinggi dan kemiringan bodi
- Berjalan di permukaan datar, tanjakan 10°, dan tonjolan sampai 15 mm
- Menjaga bodi tetap datar dengan bantuan IMU

**Tidak termasuk v1.0.0**

- Tangga, lompat, dan lari
- Sensor kontak kaki
- Kamera dan navigasi otonom
- Kebijakan gerak berbasis reinforcement learning

## 2. Konsep desain

- **Bodi segi delapan simetris.** Empat kaki dipasang di sisi diagonal (45°, 135°, 225°, 315°), jadi semua arah gerak setara.
- **Empat kaki identik.** Satu desain kaki dicetak empat kali. Suku cadang juga cukup satu jenis.
- **Gaya gothic yang fungsional.** Pelat atas memakai pola *rose window*. Tibia melengkung dan meruncing seperti lengkungan katedral. Lubang pola sekaligus mengurangi massa.
- **Warna:** hitam matte dengan aksen ungu.

## 3. Ringkasan spesifikasi

| Parameter | Nilai |
|---|---|
| Jumlah kaki | 4 |
| Sendi per kaki | 3 (coxa, femur, tibia) |
| Total aktuator | 12 |
| Ukuran saat berdiri (P × L × T) | 203 × 203 × 85 mm |
| Lebar bodi (sisi ke sisi) | 116 mm |
| Jarak pusat bodi ke telapak | 133 mm |
| Jarak antar telapak bersebelahan | 188 mm |
| Tinggi sumbu femur saat berdiri | 45 mm |
| Jarak bebas perut ke lantai | 32 mm (hasil CAD) |
| Massa target | maksimal 450 g |
| Kecepatan target (crawl) | 5 cm/s |
| Waktu operasi | 20-30 menit (est.) |
| Kontrol | WiFi atau Bluetooth lewat ESP32 |

## 4. Geometri kaki

| Link | Panjang | Definisi |
|---|---|---|
| Coxa | 28 mm | Sumbu yaw ke sumbu femur |
| Femur | 45 mm | Sumbu femur ke sumbu tibia |
| Tibia | 70 mm | Sumbu tibia ke ujung telapak |

**Postur netral**

- Femur naik 30° dari horizontal
- Tibia miring keluar 15° dari vertikal
- Sudut dalam lutut 75°
- Jarak horizontal sumbu femur ke telapak: 57 mm

**Rentang sendi awal**

| Sendi | Rentang | Alasan |
|---|---|---|
| Coxa (yaw) | -35° s.d. +35° | Langkah ±25 mm membutuhkan sekitar ±16° |
| Femur (pitch) | -20° s.d. +75° | Angkat kaki 30 mm membutuhkan sekitar 69° |
| Lutut (sudut dalam) | 45° s.d. 130° | Rentang kerja yang dihitung sekitar 56° s.d. 101° |

Pasang horn servo pada posisi netral supaya rentang gerak tersedia di kedua arah.

## 5. Aktuator

Servo acuan: **MG90S full metal gear**.

| Parameter | Nilai |
|---|---|
| Tegangan | 4,8-6 V |
| Torsi stall | 1,8 kg·cm (4,8 V), 2,2 kg·cm (6 V) |
| Kecepatan tanpa beban | 0,08 s/60° (6 V) |
| Arus saat bergerak | 100-250 mA |
| Arus stall | sekitar 700-860 mA, tergantung datasheet |
| Dimensi bodi | 22,8 × 12,2 × 28,5 mm |
| Massa | 13,4 g |

Kualitas MG90S di pasaran bervariasi. Ukur dimensi dan torsi unit yang dibeli sebelum mengunci CAD.

### Beban torsi femur

Rumus: `torsi = (massa / jumlah kaki menapak) × 5,7 cm`

| Massa robot | 3 kaki menapak | 2 kaki menapak |
|---|---|---|
| 400 g | 0,76 kg·cm (35%) | 1,14 kg·cm (52%) |
| **450 g** | **0,86 kg·cm (39%)** | **1,28 kg·cm (58%)** |
| 500 g | 0,95 kg·cm (43%) | 1,43 kg·cm (65%) |

Persentase dihitung terhadap torsi stall 2,2 kg·cm. Rumus ini statis dan menganggap beban terbagi rata, jadi beban nyata saat berjalan bisa lebih tinggi. Karena itu crawl menjadi gait utama.

## 6. Anggaran massa

| Bagian | Massa |
|---|---|
| 12 servo MG90S | 160,8 g |
| Komponen cetak 3D | 123 g (CAD, dihitung padat) |
| Baterai 2S 1000 mAh | 60 g (est.) |
| 2 UBEC | 22 g (est.) |
| Buck converter 5 V | 3 g (est.) |
| ESP32 | 10 g (est.) |
| MPU6050 | 2 g (est.) |
| Kabel dan konektor | 35 g (est.) |
| Baut dan insert | 20 g (est.) |
| **Total** | **sekitar 436 g** |

Cadangan terhadap batas 450 g hanya sekitar 14 g. Kalau CAD melebihi target, kurangi massa cetakan terlebih dahulu.

## 7. Elektronik

| Komponen | Fungsi |
|---|---|
| ESP32 DevKit V1 Type-C (sudah ada) | Inverse kinematics, gait, komunikasi, dan 12 kanal PWM servo (LEDC) |
| MPU6050 (GY-521) | Roll dan pitch bodi |
| 2 UBEC 3 A (maks. 5 A), output 6 V | Daya servo, masing-masing untuk 2 kaki |
| Buck converter 5 V | Daya ESP32, terpisah dari servo |
| LiPo 2S 7,4 V 1000 mAh, minimal 20C, **maksimal 72 × 35 × 17 mm** | Sumber daya |
| Saklar dan sekring | Pemutus daya utama |

### Distribusi daya

```text
LiPo 2S -> sekring -> saklar -+-> UBEC A (6 V) -> servo kaki 1 dan 2
                              +-> UBEC B (6 V) -> servo kaki 3 dan 4
                              +-> buck 5 V -----> ESP32 -> 3,3 V -> MPU6050
```

### Anggaran arus servo

| Kondisi | Per UBEC (6 servo) | Total (12 servo) |
|---|---|---|
| Bergerak normal | 0,6-1,5 A | 1,2-3,0 A |
| Semua stall (0,7 A per servo) | 4,2 A | 8,4 A |

### Aturan kabel

- **Jangan menyambungkan output kedua UBEC.** Buat dua jalur 6 V terpisah di papan distribusi.
- Sinyal PWM servo langsung dari pin ESP32 (3,3 V). Uji dengan satu servo sebelum merakit semuanya.
- Sambungkan semua ground menjadi satu.
- Jangan memberi daya servo dari pin ESP32.
- Pasang kapasitor sekitar 1000 µF di setiap jalur 6 V.

### Pin ESP32

| Kaki | Coxa | Femur | Tibia | Jalur daya |
|---|---|---|---|---|
| 1 (45°) | GPIO 13 | GPIO 27 | GPIO 26 | UBEC A |
| 2 (135°) | GPIO 25 | GPIO 33 | GPIO 32 | UBEC A |
| 3 (225°) | GPIO 23 | GPIO 19 | GPIO 18 | UBEC B |
| 4 (315°) | GPIO 17 | GPIO 16 | GPIO 4 | UBEC B |

| Pin | Fungsi |
|---|---|
| GPIO 21 | I2C SDA (MPU6050, alamat `0x68`) |
| GPIO 22 | I2C SCL |
| GPIO 34 | Pembacaan tegangan baterai lewat pembagi tegangan |

Pin strapping (0, 2, 5, 12, 15) dan GPIO 14 sengaja tidak dipakai, supaya servo tidak bergerak liar atau mengganggu proses boot. Cocokkan nomor pin dengan label di board sebelum menyolder.

### Keselamatan baterai

- Hentikan robot saat baterai mencapai 7,0 V (3,5 V per sel).
- Isi daya hanya dengan balance charger, di permukaan tahan api, dan selalu diawasi.
- Jangan memakai baterai yang menggembung, bocor, atau penyok.

## 8. Komponen cetak

| Komponen | Jumlah | Material |
|---|---|---|
| `Body_Upper`: dudukan servo coxa dan elektronik | 1 | PETG |
| `Body_Lower`: pasak coxa dan rangka baterai | 1 | PETG |
| `Battery_Door`: pintu baterai di bawah | 1 | PETG |
| `Rose_Cover`: tutup *rose window* | 1 | PETG |
| Coxa | 4 | PETG |
| Femur luar (sisi horn) | 4 | PETG |
| Femur dalam (sisi pivot, dengan jembatan) | 4 | PETG |
| Tibia | 4 | PETG |
| Telapak kaki | 4 | PETG, dilapisi karet atau heat shrink supaya tidak licin |

**Pengaturan cetak awal**

- Layer 0,2 mm, 3-4 perimeter, infill 20-30%
- Clearance kantong servo 0,3 mm per sisi, diverifikasi dengan cetakan uji
- Arah layer femur dan tibia sejajar panjang link, supaya tidak patah di antara layer

### Massa hasil CAD per kaki

Volume dari Fusion, dihitung sebagai PETG padat 1,27 g/cm³.

| Komponen | Volume | Massa |
|---|---|---|
| Coxa | 5,12 cm³ | 6,5 g |
| Femur luar | 1,72 cm³ | 2,2 g |
| Femur dalam | 2,95 cm³ | 3,8 g |
| Tibia | 4,65 cm³ | 5,9 g |
| Telapak | 0,42 cm³ | 0,5 g |
| **Total per kaki** | **14,87 cm³** | **18,9 g** |

Empat kaki memakai sekitar 76 g.

### Massa hasil CAD bodi

| Komponen | Massa |
|---|---|
| `Body_Upper` | 16,5 g |
| `Body_Lower` | 13,4 g |
| `Battery_Door` | 4,4 g |
| `Rose_Cover` | 12,9 g |
| **Total bodi** | **47,2 g** |

Total cetakan robot: 123 g dari anggaran 125 g.

## 9. Parameter untuk Fusion

Parameter utama di `ATTER_v1.0.0`:

| Nama | Nilai (mm) | Keterangan |
|---|---|---|
| `coxa_len` | 28 | Sumbu yaw ke sumbu femur |
| `femur_len` | 45 | Sumbu femur ke sumbu tibia |
| `tibia_len` | 70 | Sumbu tibia ke telapak |
| `servo_l`, `servo_w`, `servo_h` | 22.8, 12.2, 28.5 | Ukur dari servo asli |
| `servo_shaft_off` | 5.9 | Pusat poros ke ujung terdekat bodi servo, ukur |
| `servo_tab_l`, `servo_tab_z` | 32.5, 15.9 | Panjang dan tinggi telinga servo, ukur |
| `horn_z`, `horn_arm`, `horn_w`, `horn_t` | 27.2, 17, 5.8, 1.6 | Posisi dan ukuran horn, ukur |
| `servo_clear` | 0.3 | Clearance per sisi |
| `wall` | 2.0 | Tebal dinding dudukan servo |
| `plate_t` | 3.2 | Tebal pelat horn |

Bodi: lebar 116 mm, sumbu coxa di radius 48 mm, pelat atas dan bawah 2,4 mm, tutup dan pintu baterai 1,6 mm. Nilai bodi ini belum menjadi parameter di Fusion.

Mengubah nilai di dialog *Change Parameters* tidak otomatis mengubah bentuk. `atter_leg.py` hanya berisi bentuk dasar. Perampingan dan sendi ada di file Fusion, belum di skrip.

**Keputusan dari CAD**

- Servo coxa dipasang terbalik, poros menghadap ke bawah. Kalau dipasang tegak, bagian bawahnya hanya sekitar 6 mm dari lantai.
- Femur dibuat dua pelat yang disatukan sekrup M2, supaya bisa dirakit mengapit servo.
- Setiap sendi ditopang di dua sisi. Femur dan tibia: horn servo dan pivot M3. Coxa: horn servo di atas dan lubang bearing 6,3 mm di bawah.
- **Pasak 6 mm di `Body_Lower` masuk ke lubang bawah tiap coxa.** Jangan dihilangkan, karena pasak ini menahan beban tekuk kaki bersama poros servo.
- Lebar bodi naik dari 110 ke 116 mm, supaya pelat punya tepi yang cukup di luar servo coxa.
- Servo coxa sejajar sisi bodi, sehingga bagian tengah kosong untuk baterai dan ESP32.
- Baterai dilepas lewat pintu bawah. Port USB ESP32 bisa dicapai dari depan atau belakang.
- Arah depan robot berada di antara kaki 1 dan kaki 4.
- Titik berat berada di tengah robot, sekitar 54 mm dari lantai (perkiraan, belum termasuk kabel dan baut).
- Uji satu kaki: 54 pose. Uji robot lengkap: 36 pose seragam dan 43 pose acak dengan sudut berbeda di tiap kaki. Semuanya tanpa tabrakan, dan urutan perakitan bebas halangan.
- Batas lutut +45° menyisakan celah sekitar 1-1,5 mm ke jembatan femur. Pada +52° tibia sudah membentur, jadi jangan diperlebar.
- Langkah ke arah dalam dibatasi 15 mm, supaya kaki yang sedang diangkat tidak melewati batas lutut.
- Celah baterai ke coxa hanya 0,6 mm. Pilih baterai yang lebih tipis dari 17 mm kalau ada.

**Urutan perakitan**

1. Pasang horn ke coxa dan femur, lalu servo femur dan tibia ke dudukannya.
2. Rakit femur dalam, pivot M3, lalu femur luar.
3. Masukkan servo coxa ke `Body_Upper` dari atas, lalu kencangkan.
4. Set semua servo ke posisi tengah, lalu pasang keempat kaki ke servo coxa.
5. Pasang `Body_Lower` dari bawah sampai keempat pasaknya masuk ke coxa.
6. Pasang elektronik, `Rose_Cover`, baterai, lalu `Battery_Door`.

**Belum ditempatkan di CAD:** sekring, saklar, kapasitor, papan distribusi daya, dan jalur kabel.

**Arah sendi di Fusion**

Nama sendi memakai awalan kaki `L1` sampai `L4`, misalnya `L1_J1_Coxa`.

| Sendi | Rentang | Netral | Arah positif |
|---|---|---|---|
| `J1_Coxa` | -35° s.d. +35° | 0° | Searah jarum jam dilihat dari atas |
| `J2_Femur` | -75° s.d. +20° | -30° | Femur turun |
| `J3_Knee` | -40° s.d. +45° | +15° | Telapak bergerak ke dalam |

Sudut dalam lutut = 90° - `J3_Knee`.

**Urutan pengerjaan**

1. Buat model servo dari hasil ukur unit asli.
2. (Selesai) Buat satu kaki lengkap: coxa, femur, tibia, dan telapak.
3. (Selesai) Tambahkan revolute joint beserta batas sudutnya, lalu cek tabrakan: 54 pose pada bentuk final, 0 tabrakan.
4. (Selesai) Buat bodi dan pasang empat kaki.
5. (Sebagian) Tempatkan elektronik dan baterai. Jalur kabel belum.
6. (Selesai) Tambahkan pola gothic.
7. (Selesai) Cek massa terhadap batas 450 g.
8. (Selesai) Ekspor STL dan STEP ke `robots/v1/cad/`.

## 10. Parameter untuk MuJoCo

| Parameter | Nilai awal |
|---|---|
| Aktuator | `position` |
| `forcerange` | -0.216 s.d. 0.216 N·m |
| Batas torsi (bagian dari stall) | RMS 40%; rata-rata 100 ms 50% (medan dan rough 70%); stall 0,05 s berturut-turut |
| Batas torsi saat servo dilemahkan dalam uji | RMS 50%; rata-rata 100 ms 80%; stall 0,05 s berturut-turut |
| Kecepatan maksimal tanpa beban | 13,1 rad/s |
| Skala mesh dari mm | `0.001 0.001 0.001` |
| Bentuk collision | Kapsul, box, dan bola |
| Gesekan telapak | 0,8 (est.) |

`forcerange` tidak membatasi kecepatan servo. Batasi laju perubahan target sudut di controller. Nilai `kp`, `damping`, dan `armature` perlu dituning.

**Hasil uji berdiri di MuJoCo:** massa 435 g, titik berat 55 mm dari lantai, dan torsi femur 0,051 N·m (23% stall) dengan empat kaki menapak.

**Arah sendi di MuJoCo dan kode berbeda dari Fusion:** coxa positif berlawanan jarum jam, femur positif naik (netral +30°), lutut positif ke dalam (netral +15°). Nilai lengkap ada di `config.yaml`.

## 11. Gerak dan kontrol

**Crawl (utama).** Satu kaki diangkat, tiga kaki menapak. Pada postur netral, pusat massa berada tepat di tepi segitiga tumpuan begitu satu kaki diangkat. Bodi harus digeser 15-20 mm menjauhi kaki yang akan diangkat, sebelum kaki itu lepas dari lantai.

**Trot (eksperimen).** Dua kaki diagonal bergerak bersamaan. Lebih cepat, tetapi beban servo lebih tinggi dan keseimbangannya dinamis.

**Alur kontrol**

```text
Perintah (vx, vy, yaw) -> gait -> posisi telapak -> IK 3 sendi -> batas sudut dan laju -> PWM
                                       ^
                           koreksi roll/pitch dari IMU
```

**Batasan medan.** MG90S tidak mengirim posisi atau beban ke ESP32, dan v1.0.0 tidak punya sensor kontak. Robot dapat meratakan bodi, tetapi tidak tahu kapan telapak menyentuh lantai.

## 12. Perkiraan biaya

Harga listing daring diperiksa pada 24 Desember 2026. Ongkos kirim belum termasuk.

| Komponen | Jumlah | Target hemat | Batas atas |
|---|---|---|---|
| ESP32 DevKit V1 Type-C | 1 | Sudah ada | Sudah ada |
| MG90S full metal gear (12 + 1 cadangan) | 13 | Rp364.000 | Rp520.000 |
| MPU6050 | 1 | Rp30.000 | Rp60.000 |
| UBEC 3 A / maks. 5 A | 2 | Rp120.000 | Rp176.000 |
| Buck converter 5 V | 1 | Rp30.000 | Rp35.000 |
| LiPo 2S 1000 mAh, minimal 20C | 1 | Rp135.000 | Rp200.000 |
| Charger balance B3 | 1 | Rp54.000 | Rp110.000 |
| Filamen PETG 1 kg (cetak sendiri) | 1 | Rp153.000 | Rp221.000 |
| Kabel, baut, saklar, sekring, kapasitor (est.) | 1 set | Rp80.000 | Rp180.000 |
| **Total** | | **Rp966.000** | **Rp1.502.000** |

**Catatan**

- Tanpa membeli charger, target hemat menjadi Rp912.000.
- Tidak ada biaya jasa cetak. ATTER hanya memakai sekitar 150 g dari 1 kg PETG (senilai sekitar Rp23.000), jadi sisanya cukup untuk cetak ulang dan robot berikutnya.
- Harga LiPo berasal dari listing Desember 2025, jadi paling perlu dicek ulang.
- Jangan memakai baterai transmitter 3C atau servo SG90 sebagai pengganti.
- Tahap pertama cukup membeli 3 servo dan 1 rol PETG untuk mencetak satu kaki, sekitar Rp240.000.

**Sumber harga**

- [MG90S](https://www.tokopedia.com/find/servo-mg90s)
- [MPU6050](https://www.tokopedia.com/find/sensor-mpu6050)
- [UBEC 5 A dan buck converter](https://www.tokopedia.com/find/ubec-5a)
- [UBEC 8 A](https://www.tokopedia.com/find/ubec-8a)
- [LiPo 1000 mAh](https://www.tokopedia.com/find/lipo-1000mah)
- [Charger B3](https://www.tokopedia.com/find/charger-lipo-b3)
- [Filamen PETG Sunlu](https://www.tokopedia.com/find/filament-petg-sunlu), [Filamen PETG lainnya](https://www.tokopedia.com/find/filament-petg)
- [Datasheet MG90S, AZ-Delivery](https://cdn.shopify.com/s/files/1/1509/1638/files/MG90S_Micro_Servo_Datenblatt_AZ-Delivery_Vertriebs_GmbH.pdf)

## 13. Kriteria selesai v1.0.0

**Simulasi**

- [ ] Berjalan 2 m ke empat arah tanpa jatuh
- [ ] Berputar 360° di tempat
- [ ] Melewati tanjakan 10° dan tonjolan 15 mm
- [ ] Torsi rata-rata tiap sendi di bawah 50% stall saat crawl
- [ ] Massa model sesuai hasil CAD

**Sebelum membeli semua komponen**

- [ ] Beli 1-2 servo, lalu ukur dimensi dan torsinya
- [ ] Cetak dan uji satu kaki lengkap
- [ ] Perbarui massa, biaya, dan parameter di dokumen ini

## 14. Risiko

| Risiko | Penanganan |
|---|---|
| Massa melebihi 450 g | Kurangi infill dan tebal dinding, perbesar lubang pola |
| Torsi servo di bawah spesifikasi | Uji sampel, pendekkan femur, atau naik kelas servo |
| ESP32 reset saat servo menarik arus besar | Buck 5 V terpisah, kapasitor, dan ground yang baik |
| Kaki goyang karena gear servo longgar | Tambahkan penyangga poros di sisi berlawanan dari horn |
| Hasil simulasi berbeda dari robot asli | Ukur massa, gesekan, dan respons servo, lalu perbarui MJCF |
