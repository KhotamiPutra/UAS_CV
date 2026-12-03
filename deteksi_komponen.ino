#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>

// ==========================================
// KONFIGURASI WI-FI ACCESS POINT (TANPA INTERNET)
// ==========================================
const char* AP_SSID = "Sorter_Stepper_Kalibrasi";
const char* AP_PASS = "12345678";

ESP8266WebServer server(80);

// ==========================================
// KONFIGURASI PIN STEPPER 1 (D1, D2, D3, D4)
// ==========================================
const int S1_IN1 = 5;   // D1
const int S1_IN2 = 4;   // D2
const int S1_IN3 = 0;   // D3
const int S1_IN4 = 2;   // D4

// ==========================================
// KONFIGURASI PIN STEPPER 2 (D5, D6, D7, D8)
// ==========================================
const int S2_IN1 = 14;  // D5
const int S2_IN2 = 12;  // D6
const int S2_IN3 = 13;  // D7
const int S2_IN4 = 15;  // D8

// Urutan 8 langkah (Half-Step) standar 28BYJ-48
const int stepSequence[8][4] = {
  {1, 0, 0, 0},
  {1, 1, 0, 0},
  {0, 1, 0, 0},
  {0, 1, 1, 0},
  {0, 0, 1, 0},
  {0, 0, 1, 1},
  {0, 0, 0, 1},
  {1, 0, 0, 1}
};

const int STEPS_PER_REV = 4096;

// Posisi langkah absolut saat ini
long posisiLangkahS1 = 0;
long posisiLangkahS2 = 0;

// Parameter sudut operasional (bisa diubah dinamis lewat Web)
int sudutJatuhS1   = 30;   // Default Stepper 1: 0 -> 30 derajat
int sudutKananS2   = 15;   // Default Perintah '1' (IC)
int sudutTengahS2  = 0;    // Default Perintah '2' (LED)
int sudutKiriS2    = -15;  // Default Perintah '3' (Resistor)

void setup() {
  Serial.begin(115200);

  pinMode(S1_IN1, OUTPUT); pinMode(S1_IN2, OUTPUT);
  pinMode(S1_IN3, OUTPUT); pinMode(S1_IN4, OUTPUT);

  pinMode(S2_IN1, OUTPUT); pinMode(S2_IN2, OUTPUT);
  pinMode(S2_IN3, OUTPUT); pinMode(S2_IN4, OUTPUT);

  matikanKoilS1();
  matikanKoilS2();

  // Jalankan Wi-Fi Access Point
  WiFi.mode(WIFI_AP);
  WiFi.softAP(AP_SSID, AP_PASS);

  // Routing Halaman Web
  server.on("/", handleRoot);
  server.on("/moveS1", handleMoveS1);
  server.on("/moveS2", handleMoveS2);
  server.on("/zeroS1", handleZeroS1);
  server.on("/zeroS2", handleZeroS2);
  server.on("/setConfig", handleSetConfig);
  server.on("/testCycle", handleTestCycle);
  server.begin();

  Serial.println("READY");
}

void loop() {
  // 1. Layani permintaan dari halaman Web
  server.handleClient();

  // 2. Layani perintah Serial UART dari Python deteksi objek
  if (Serial.available() > 0) {
    char cmd = Serial.read();

    if (cmd == '1') {
      gerakKeSudutS2(sudutKananS2);
    } else if (cmd == '2') {
      gerakKeSudutS2(sudutTengahS2);
    } else if (cmd == '3') {
      gerakKeSudutS2(sudutKiriS2);
    } else {
      return;
    }

    delay(300);
    jatuhkanKomponen();
    Serial.println("DONE");
  }
}

// ==========================================
// FUNGSI GERAK ABSOLUT STEPPER 1 & 2
// ==========================================
void gerakKeSudutS1(int sudutTarget) {
  long langkahTarget = ((long)sudutTarget * STEPS_PER_REV) / 360;
  long selisihLangkah = langkahTarget - posisiLangkahS1;

  if (selisihLangkah > 0) {
    putarStepper(S1_IN1, S1_IN2, S1_IN3, S1_IN4, selisihLangkah, true, 1200);
  } else if (selisihLangkah < 0) {
    putarStepper(S1_IN1, S1_IN2, S1_IN3, S1_IN4, -selisihLangkah, false, 1200);
  }

  posisiLangkahS1 = langkahTarget;
  matikanKoilS1();
}

void gerakKeSudutS2(int sudutTarget) {
  long langkahTarget = ((long)sudutTarget * STEPS_PER_REV) / 360;
  long selisihLangkah = langkahTarget - posisiLangkahS2;

  if (selisihLangkah > 0) {
    putarStepper(S2_IN1, S2_IN2, S2_IN3, S2_IN4, selisihLangkah, true, 1200);
  } else if (selisihLangkah < 0) {
    putarStepper(S2_IN1, S2_IN2, S2_IN3, S2_IN4, -selisihLangkah, false, 1200);
  }

  posisiLangkahS2 = langkahTarget;
  matikanKoilS2();
}

void jatuhkanKomponen() {
  // Miring ke sudut jatuh (default 30 derajat)
  gerakKeSudutS1(sudutJatuhS1);

  // Sentakan kecil anti-nyangkut (2x)
  for (int k = 0; k < 2; k++) {
    putarStepper(S1_IN1, S1_IN2, S1_IN3, S1_IN4, 25, false, 1000);
    putarStepper(S1_IN1, S1_IN2, S1_IN3, S1_IN4, 25, true, 1000);
  }

  delay(600);

  // Kembali ke posisi 0 derajat (steady)
  gerakKeSudutS1(0);
}

void putarStepper(int p1, int p2, int p3, int p4, long jumlahLangkah, bool searahJarumJam, int jedaMikrodetik) {
  for (long i = 0; i < jumlahLangkah; i++) {
    int fase = searahJarumJam ? (i % 8) : (7 - (i % 8));
    digitalWrite(p1, stepSequence[fase][0]);
    digitalWrite(p2, stepSequence[fase][1]);
    digitalWrite(p3, stepSequence[fase][2]);
    digitalWrite(p4, stepSequence[fase][3]);
    delayMicroseconds(jedaMikrodetik);
    yield();
  }
}

void matikanKoilS1() {
  digitalWrite(S1_IN1, LOW); digitalWrite(S1_IN2, LOW);
  digitalWrite(S1_IN3, LOW); digitalWrite(S1_IN4, LOW);
}

void matikanKoilS2() {
  digitalWrite(S2_IN1, LOW); digitalWrite(S2_IN2, LOW);
  digitalWrite(S2_IN3, LOW); digitalWrite(S2_IN4, LOW);
}

// ==========================================
// HANDLER WEB SERVER (KALIBRASI DINAMIS)
// ==========================================
void handleMoveS1() {
  if (server.hasArg("deg")) {
    gerakKeSudutS1(server.arg("deg").toInt());
  }
  server.sendHeader("Location", "/");
  server.send(303);
}

void handleMoveS2() {
  if (server.hasArg("deg")) {
    gerakKeSudutS2(server.arg("deg").toInt());
  }
  server.sendHeader("Location", "/");
  server.send(303);
}

void handleZeroS1() {
  posisiLangkahS1 = 0;
  server.sendHeader("Location", "/");
  server.send(303);
}

void handleZeroS2() {
  posisiLangkahS2 = 0;
  server.sendHeader("Location", "/");
  server.send(303);
}

void handleSetConfig() {
  if (server.hasArg("s1_jatuh"))  sudutJatuhS1  = server.arg("s1_jatuh").toInt();
  if (server.hasArg("s2_kanan"))  sudutKananS2  = server.arg("s2_kanan").toInt();
  if (server.hasArg("s2_tengah")) sudutTengahS2 = server.arg("s2_tengah").toInt();
  if (server.hasArg("s2_kiri"))   sudutKiriS2   = server.arg("s2_kiri").toInt();
  server.sendHeader("Location", "/");
  server.send(303);
}

void handleTestCycle() {
  if (server.hasArg("cmd")) {
    char cmd = server.arg("cmd")[0];
    if (cmd == '1') gerakKeSudutS2(sudutKananS2);
    else if (cmd == '2') gerakKeSudutS2(sudutTengahS2);
    else if (cmd == '3') gerakKeSudutS2(sudutKiriS2);
    delay(300);
    jatuhkanKomponen();
  }
  server.sendHeader("Location", "/");
  server.send(303);
}

void handleRoot() {
  int curDegS1 = (posisiLangkahS1 * 360) / STEPS_PER_REV;
  int curDegS2 = (posisiLangkahS2 * 360) / STEPS_PER_REV;

  String html = "<!DOCTYPE html><html><head><meta name='viewport' content='width=device-width, initial-scale=1'>";
  html += "<title>Kalibrasi Stepper Sorter</title>";
  html += "<style>body{font-family:Arial,sans-serif;max-width:480px;margin:16px auto;padding:12px;background:#f4f6f9;color:#222;}";
  html += ".card{background:#fff;padding:14px;border-radius:10px;box-shadow:0 2px 6px rgba(0,0,0,0.08);margin-bottom:14px;}";
  html += "h2{margin:0 0 8px 0;font-size:18px;color:#1f4e79;} p{margin:4px 0 10px 0;font-size:14px;}";
  html += "input[type=number]{width:80px;padding:6px;font-size:15px;border:1px solid #ccc;border-radius:6px;}";
  html += "button,a.btn{display:inline-block;padding:7px 12px;margin:3px 2px;font-size:13px;border:none;border-radius:6px;background:#1f4e79;color:#fff;text-decoration:none;cursor:pointer;}";
  html += "a.sec{background:#4a6572;} a.warn{background:#b71c1c;} a.ok{background:#2e7d32;}</style></head><body>";

  // CARD STEPPER 1
  html += "<div class='card'><h2>Stepper 1 (Penjatuh)</h2>";
  html += "<p>Posisi Saat Ini: <b>" + String(curDegS1) + "°</b></p>";
  html += "<form action='/moveS1' method='GET'>Gerak ke sudut: <input type='number' name='deg' value='" + String(curDegS1) + "'> ";
  html += "<button type='submit'>Gerakkan</button></form><div style='margin-top:8px;'>";
  html += "<a class='btn sec' href='/moveS1?deg=-5'>-5°</a>";
  html += "<a class='btn sec' href='/moveS1?deg=0'>0°</a>";
  html += "<a class='btn sec' href='/moveS1?deg=30'>30°</a>";
  html += "<a class='btn warn' href='/zeroS1'>Set Posisi Ini = 0°</a></div></div>";

  // CARD STEPPER 2
  html += "<div class='card'><h2>Stepper 2 (Pengarah Talang)</h2>";
  html += "<p>Posisi Saat Ini: <b>" + String(curDegS2) + "°</b></p>";
  html += "<form action='/moveS2' method='GET'>Gerak ke sudut: <input type='number' name='deg' value='" + String(curDegS2) + "'> ";
  html += "<button type='submit'>Gerakkan</button></form><div style='margin-top:8px;'>";
  html += "<a class='btn sec' href='/moveS2?deg=-15'>Kiri (-15°)</a>";
  html += "<a class='btn sec' href='/moveS2?deg=0'>Tengah (0°)</a>";
  html += "<a class='btn sec' href='/moveS2?deg=15'>Kanan (+15°)</a>";
  html += "<a class='btn warn' href='/zeroS2'>Set Posisi Ini = 0°</a></div></div>";

  // CARD SIMPAN SUDUT OPERASIONAL & TES SIKLUS
  html += "<div class='card'><h2>Parameter Sudut Sortir & Tes Siklus</h2>";
  html += "<form action='/setConfig' method='GET'>";
  html += "<p>Sudut Jatuh S1: <input type='number' name='s1_jatuh' value='" + String(sudutJatuhS1) + "'>°</p>";
  html += "<p>Target IC ('1'): <input type='number' name='s2_kanan' value='" + String(sudutKananS2) + "'>°</p>";
  html += "<p>Target LED ('2'): <input type='number' name='s2_tengah' value='" + String(sudutTengahS2) + "'>°</p>";
  html += "<p>Target Resistor ('3'): <input type='number' name='s2_kiri' value='" + String(sudutKiriS2) + "'>°</p>";
  html += "<button type='submit'>Simpan Parameter</button></form><hr>";
  html += "<p><b>Tes Siklus Lengkap:</b></p>";
  html += "<a class='btn ok' href='/testCycle?cmd=1'>Tes IC ('1')</a>";
  html += "<a class='btn ok' href='/testCycle?cmd=2'>Tes LED ('2')</a>";
  html += "<a class='btn ok' href='/testCycle?cmd=3'>Tes Resistor ('3')</a></div>";

  html += "</body></html>";
  server.send(200, "text/html", html);
}