// Actuador del clasificador de fresas.
// Recibe por serie (9600 baudios) el resultado del modelo:
//   'B' = fresa en buen estado -> salida en ALTO
//   'M' = fresa en mal estado  -> salida en BAJO
// Por defecto usa el LED integrado; cambia PIN_SALIDA para manejar un
// relé, un servo o la compuerta de descarte.

const int PIN_SALIDA = LED_BUILTIN;

void setup() {
  Serial.begin(9600);
  pinMode(PIN_SALIDA, OUTPUT);
}

void loop() {
  if (Serial.available() > 0) {
    char estado = Serial.read();
    if (estado == 'B') {
      digitalWrite(PIN_SALIDA, HIGH);
    } else if (estado == 'M') {
      digitalWrite(PIN_SALIDA, LOW);
    }
  }
}
