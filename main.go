package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os/exec"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Mat = matriks n x n, yaitu slice berisi baris-baris bilangan bulat
type Mat [][]int

// newMat membuat matriks n x n yang semua isinya 0
func newMat(n int) Mat {
	var m Mat // matriks hasil
	var i int // penunjuk baris

	m = make(Mat, n)
	for i = 0; i < n; i++ {
		m[i] = make([]int, n)
	}
	return m
}

// generate membuat matriks n x n berisi 0/1 secara acak (seed tetap agar hasil bisa diulang)
func generate(n int, seed uint32) Mat {
	var m Mat    // matriks hasil
	var s uint32 // bilangan acak berjalan
	var i, j int // i = baris, j = kolom

	m = newMat(n)
	s = seed
	for i = 0; i < n; i++ {
		for j = 0; j < n; j++ {
			s = s*1664525 + 1013904223
			if float64(s)/4294967296.0 < 0.3 { // peluang 30% bernilai 1
				m[i][j] = 1
			}
		}
	}
	return m
}

// ---------- ALGORITMA ITERATIF: 3 loop bersarang, O(n^3) ----------
func Iteratif(A, B Mat) Mat {
	var n int       // ukuran matriks
	var C Mat       // matriks hasil
	var i, j, k int // i = baris A, j = kolom B, k = indeks yang dijumlahkan
	var t int       // penampung jumlah perkalian untuk satu sel

	n = len(A)
	C = newMat(n)
	for i = 0; i < n; i++ {
		for j = 0; j < n; j++ {
			t = 0
			for k = 0; k < n; k++ {
				t += A[i][k] * B[k][j]
			}
			C[i][j] = t
		}
	}
	return C
}

// ---------- ALGORITMA REKURSIF: Strassen, T(n)=7T(n/2)+O(n^2) => O(n^2.807) ----------

// add menghitung x + s*y (s = 1 untuk penjumlahan, s = -1 untuk pengurangan)
func add(x, y Mat, s int) Mat {
	var n int    // ukuran matriks
	var r Mat    // matriks hasil
	var i, j int // i = baris, j = kolom

	n = len(x)
	r = newMat(n)
	for i = 0; i < n; i++ {
		for j = 0; j < n; j++ {
			r[i][j] = x[i][j] + s*y[i][j]
		}
	}
	return r
}

// block mengambil submatriks h x h yang pojok kiri-atasnya di baris r, kolom c
func block(m Mat, r, c, h int) Mat {
	var b Mat // submatriks hasil
	var i int // penunjuk baris

	b = newMat(h)
	for i = 0; i < h; i++ {
		copy(b[i], m[r+i][c:c+h])
	}
	return b
}

// strassen mengalikan A dan B (ukuran harus pangkat 2) secara rekursif
func strassen(A, B Mat) Mat {
	var n, h int                       // n = ukuran matriks, h = setengah n
	var i int                          // penunjuk baris
	var a, b, c, d Mat                 // 4 blok matriks A
	var e, f, g, k Mat                 // 4 blok matriks B
	var p1, p2, p3, p4, p5, p6, p7 Mat // 7 hasil perkalian Strassen
	var c11, c12, c21, c22 Mat         // 4 blok matriks hasil
	var C Mat                          // matriks hasil gabungan

	n = len(A)
	if n == 1 { // basis rekursi: perkalian dua angka
		C = newMat(1)
		C[0][0] = A[0][0] * B[0][0]
		return C
	}
	h = n / 2

	// bagi A dan B menjadi 4 blok
	a = block(A, 0, 0, h)
	b = block(A, 0, h, h)
	c = block(A, h, 0, h)
	d = block(A, h, h, h)
	e = block(B, 0, 0, h)
	f = block(B, 0, h, h)
	g = block(B, h, 0, h)
	k = block(B, h, h, h)

	// 7 pemanggilan rekursif (cara biasa butuh 8)
	p1 = strassen(a, add(f, k, -1))
	p2 = strassen(add(a, b, 1), k)
	p3 = strassen(add(c, d, 1), e)
	p4 = strassen(d, add(g, e, -1))
	p5 = strassen(add(a, d, 1), add(e, k, 1))
	p6 = strassen(add(b, d, -1), add(g, k, 1))
	p7 = strassen(add(a, c, -1), add(e, f, 1))

	// susun 4 blok hasil
	c11 = add(add(p5, p4, 1), add(p6, p2, -1), 1)
	c12 = add(p1, p2, 1)
	c21 = add(p3, p4, 1)
	c22 = add(add(p5, p1, 1), add(p3, p7, 1), -1)

	// gabungkan 4 blok menjadi satu matriks
	C = newMat(n)
	for i = 0; i < h; i++ {
		copy(C[i], c11[i])
		copy(C[i][h:], c12[i])
		copy(C[h+i], c21[i])
		copy(C[h+i][h:], c22[i])
	}
	return C
}

// padMatrix memperbesar matriks x (ukuran n) menjadi ukuran m dengan isian 0
func padMatrix(x Mat, n, m int) Mat {
	var r Mat // matriks hasil padding
	var i int // penunjuk baris

	r = newMat(m)
	for i = 0; i < n; i++ {
		copy(r[i], x[i])
	}
	return r
}

// Rekursif memanggil Strassen. Strassen butuh n pangkat 2, jadi matriks diberi padding nol lalu hasilnya dipotong lagi
func Rekursif(A, B Mat) Mat {
	var n int      // ukuran asli
	var m int      // ukuran pangkat 2 terdekat
	var i int      // penunjuk baris
	var pa, pb Mat // A dan B setelah padding
	var R Mat      // hasil perkalian ukuran m
	var C Mat      // hasil akhir ukuran n

	n = len(A)
	m = 1
	for m < n {
		m = m * 2
	}
	pa = padMatrix(A, n, m)
	pb = padMatrix(B, n, m)
	R = strassen(pa, pb)
	C = newMat(n)
	for i = 0; i < n; i++ {
		copy(C[i], R[i][:n])
	}
	return C
}

// ---------- PENGUKURAN RUNNING TIME ----------

// measure menjalankan fn berulang sampai >= 30 ms, lalu mengembalikan rata-rata waktu per eksekusi (ms)
func measure(fn func() Mat) (float64, Mat) {
	var start time.Time       // waktu mulai
	var elapsed time.Duration // total waktu berjalan
	var reps int              // jumlah pengulangan
	var r Mat                 // hasil perkalian terakhir
	var ms float64            // rata-rata waktu (milidetik)

	start = time.Now()
	reps = 0
	for {
		r = fn()
		reps++
		elapsed = time.Since(start)
		if elapsed > 30*time.Millisecond || reps >= 2000 {
			break
		}
	}
	ms = float64(elapsed.Microseconds()) / 1000.0 / float64(reps)
	return ms, r
}

// same memeriksa apakah dua matriks isinya persis sama
func same(a, b Mat) bool {
	var i, j int // i = baris, j = kolom

	for i = range a {
		for j = range a[i] {
			if a[i][j] != b[i][j] {
				return false
			}
		}
	}
	return true
}

// Row = satu baris tabel hasil untuk satu ukuran n
type Row struct {
	N    int     `json:"n"`
	Iter float64 `json:"iter"` // ms, -1 = tidak dijalankan
	Rec  float64 `json:"rec"`
	Same int     `json:"same"` // 1 sama, 0 beda, -1 tidak dicek
}

// handleRun melayani permintaan dari tombol "Jalankan" di web
func handleRun(w http.ResponseWriter, r *http.Request) {
	var q url.Values      // parameter dari alamat permintaan
	var useI, useR bool   // apakah iteratif / rekursif dipilih
	var seen map[int]bool // ukuran n yang sudah dimasukkan (cegah duplikat)
	var ns []int          // daftar ukuran n yang valid
	var parts []string    // potongan teks ukuran setelah dipisah koma
	var idx int           // penunjuk potongan
	var n int             // satu ukuran n
	var err error         // kesalahan saat mengubah teks ke angka
	var rows []Row        // seluruh baris hasil
	var row Row           // satu baris hasil
	var A, B Mat          // dua matriks yang dikalikan
	var ci, cr Mat        // hasil iteratif dan hasil rekursif

	q = r.URL.Query()
	useI = q.Get("it") == "1"
	useR = q.Get("re") == "1"
	seen = map[int]bool{}
	parts = strings.Split(q.Get("sizes"), ",")
	for idx = 0; idx < len(parts); idx++ {
		n, err = strconv.Atoi(strings.TrimSpace(parts[idx]))
		if err == nil && n >= 1 && n <= 256 && !seen[n] {
			seen[n] = true
			ns = append(ns, n)
		}
	}
	sort.Ints(ns)

	rows = []Row{}
	for idx = 0; idx < len(ns); idx++ {
		n = ns[idx]
		A = generate(n, 7)
		B = generate(n, 99)
		row = Row{N: n, Iter: -1, Rec: -1, Same: -1}
		if useI {
			row.Iter, ci = measure(func() Mat { return Iteratif(A, B) })
		}
		if useR {
			row.Rec, cr = measure(func() Mat { return Rekursif(A, B) })
		}
		if useI && useR {
			row.Same = 0
			if same(ci, cr) {
				row.Same = 1
			}
		}
		rows = append(rows, row)
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(rows)
}

func main() {
	var alamat string // alamat web
	var err error     // kesalahan saat server dijalankan

	alamat = "http://localhost:8080"
	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		fmt.Fprint(w, page)
	})
	http.HandleFunc("/api/run", handleRun)
	fmt.Println("Server berjalan di", alamat, "(tekan Ctrl+C untuk berhenti)")

	// buka browser otomatis setelah server siap
	go func() {
		var cmd *exec.Cmd // perintah pembuka browser

		time.Sleep(500 * time.Millisecond)
		switch runtime.GOOS {
		case "windows":
			cmd = exec.Command("rundll32", "url.dll,FileProtocolHandler", alamat)
		case "darwin":
			cmd = exec.Command("open", alamat)
		default:
			cmd = exec.Command("xdg-open", alamat)
		}
		cmd.Start()
	}()

	err = http.ListenAndServe(":8080", nil)
	if err != nil {
		fmt.Println("Gagal menjalankan server:", err)
	}
}

const page = `<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Perkalian Matriks: Iteratif vs Strassen</title>
<style>
:root{--bg:#f6f7fb;--card:#fff;--tx:#1b2030;--mu:#5d6475;--bd:#dde1ea;--a:#2563eb;--b:#e11d48;--ok:#15803d}
@media(prefers-color-scheme:dark){:root{--bg:#10131c;--card:#192033;--tx:#e8ebf3;--mu:#9aa3b8;--bd:#2b3550;--a:#60a5fa;--b:#fb7185;--ok:#4ade80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;padding:16px}
main{max-width:900px;margin:auto}h1{font-size:1.4rem;margin:0 0 4px}p.s{color:var(--mu);margin:0 0 16px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:16px;margin-bottom:14px}
h2{font-size:1rem;margin:0 0 10px}label{display:block;margin:6px 0}
input[type=text]{width:100%;padding:8px;border:1px solid var(--bd);border-radius:8px;background:var(--bg);color:var(--tx);font:inherit}
button{background:var(--a);color:#fff;border:0;border-radius:8px;padding:10px 18px;font:inherit;cursor:pointer}button:disabled{opacity:.5}
.sc{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:420px}th,td{padding:6px 9px;border-bottom:1px solid var(--bd);text-align:right}th:first-child,td:first-child{text-align:left}
canvas{width:100%;height:auto}small{color:var(--mu)}#st{margin-left:10px;color:var(--mu)}.ok{color:var(--ok)}
</style></head><body><main>
<h1>Perkalian Matriks pada Jaringan Transportasi</h1>
<p class="s">Perbandingan Iteratif O(n³) vs Rekursif Strassen O(n^log₂7), dihitung oleh server Go</p>
<div class="card"><h2>1. Pengaturan</h2>
<label><input type="checkbox" id="it" checked> Iteratif (standar, 3 loop)</label>
<label><input type="checkbox" id="re" checked> Rekursif (Strassen divide &amp; conquer)</label>
<label>Ukuran input n (pisahkan dengan koma, maksimal 256)<input type="text" id="sz" value="2,4,8,16,32,64,128,256"></label>
<small>Studi kasus: n = jumlah zona dalam jaringan transportasi. Program membuat dua matriks n × n (berisi 0 dan 1), lalu mengalikannya dengan kedua algoritma dan mengukur waktunya.</small>
<p><button id="go">Jalankan</button><span id="st"></span></p></div>
<div class="card"><h2>2. Tabel running time (ms)</h2><div class="sc"><table id="tb"><thead><tr><th>n</th><th>Iteratif</th><th>Rekursif</th><th>Rekursif / Iteratif</th><th>Hasil sama?</th></tr></thead><tbody></tbody></table></div></div>
<div class="card"><h2>3. Grafik running time</h2><canvas id="cv" width="760" height="360"></canvas></div>
</main>
<script>
const $=i=>document.getElementById(i);let rows=[];
$('go').onclick=async()=>{if(!$('it').checked&&!$('re').checked){$('st').textContent='Pilih minimal satu algoritma.';return}
 $('go').disabled=true;$('st').textContent='Menghitung di server…';
 const q='/api/run?it='+(+$('it').checked)+'&re='+(+$('re').checked)+'&sizes='+encodeURIComponent($('sz').value);
 rows=await (await fetch(q)).json();const f=v=>v<0?'–':v.toFixed(3);
 $('tb').tBodies[0].innerHTML=rows.map(r=>'<tr><td>'+r.n+'</td><td>'+f(r.iter)+'</td><td>'+f(r.rec)+'</td><td>'+(r.iter>0&&r.rec>0?(r.rec/r.iter).toFixed(2)+'×':'–')+'</td><td>'+(r.same<0?'–':r.same?'<span class="ok">✓</span>':'✗')+'</td></tr>').join('');
 draw();$('st').textContent='Selesai.';$('go').disabled=false};
function draw(){const c=$('cv'),x=c.getContext('2d'),W=c.width,H=c.height,S=getComputedStyle(document.documentElement);
 const mu=S.getPropertyValue('--mu'),ca=S.getPropertyValue('--a'),cb=S.getPropertyValue('--b');x.clearRect(0,0,W,H);
 const L=70,R=20,T=24,B=50,pw=W-L-R,ph=H-T-B,mx=Math.max(1e-6,...rows.map(r=>Math.max(r.iter,r.rec)));
 x.font='13px sans-serif';x.fillStyle=mu;x.strokeStyle=mu;
 for(let i=0;i<=4;i++){const y=T+ph-ph*i/4;x.globalAlpha=.25;x.beginPath();x.moveTo(L,y);x.lineTo(W-R,y);x.stroke();x.globalAlpha=1;x.textAlign='right';x.fillText((mx*i/4).toFixed(mx>10?0:2),L-6,y+4)}
 const px=i=>L+(rows.length<2?pw/2:pw*i/(rows.length-1));x.textAlign='center';rows.forEach((r,i)=>x.fillText(r.n,px(i),H-B+18));
 x.fillText('ukuran input n',L+pw/2,H-8);x.save();x.translate(14,T+ph/2);x.rotate(-Math.PI/2);x.fillText('waktu (ms)',0,0);x.restore();
 const ln=(k,col)=>{if(!rows.some(r=>r[k]>=0))return;x.strokeStyle=col;x.fillStyle=col;x.lineWidth=2;x.beginPath();rows.forEach((r,i)=>{const y=T+ph-ph*Math.max(r[k],0)/mx;i?x.lineTo(px(i),y):x.moveTo(px(i),y)});x.stroke();rows.forEach((r,i)=>{x.beginPath();x.arc(px(i),T+ph-ph*Math.max(r[k],0)/mx,3.5,0,7);x.fill()})};
 ln('iter',ca);ln('rec',cb);x.textAlign='left';x.fillStyle=ca;x.fillText('● Iteratif',L+10,T+4);x.fillStyle=cb;x.fillText('● Rekursif (Strassen)',L+90,T+4)}
draw();
</script></body></html>`
