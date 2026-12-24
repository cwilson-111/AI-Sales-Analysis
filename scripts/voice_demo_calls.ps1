# Reads the made-up calls in examples\demo-calls aloud with two Windows voices and
# saves them as recordings in calls\demo (ignored by git), to drop into `sca demo`.
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$root = Split-Path $PSScriptRoot
$out = Join-Path $root 'calls\demo'
New-Item -ItemType Directory -Force $out | Out-Null
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, 'Sixteen', 'Mono')

foreach ($file in Get-ChildItem (Join-Path $root 'examples\demo-calls') -Filter *.txt) {
    $speech = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try {
        $wav = Join-Path $out ($file.BaseName + '.wav')
        $speech.SetOutputToWaveFile($wav, $format)
        $prompt = New-Object System.Speech.Synthesis.PromptBuilder
        foreach ($line in Get-Content $file.FullName -Encoding UTF8) {
            if ($line -notmatch '^(Rep|Customer): (.+)$') { continue }
            $voice = if ($Matches[1] -eq 'Rep') { 'Microsoft David Desktop' } else { 'Microsoft Zira Desktop' }
            $prompt.StartVoice($voice)
            $prompt.AppendText($Matches[2])
            $prompt.EndVoice()
            $prompt.AppendBreak([TimeSpan]::FromMilliseconds(450))
        }
        $speech.Speak($prompt)
        Write-Output "saved $wav"
    }
    finally { $speech.Dispose() }
}
