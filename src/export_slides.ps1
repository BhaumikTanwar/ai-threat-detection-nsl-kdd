# Export every slide of a .pptx to PNG using the installed PowerPoint.
# Usage: powershell -NoProfile -File src/export_slides.ps1 <deck.pptx> <outDir>
param(
    [Parameter(Mandatory = $true)][string]$Deck,
    [Parameter(Mandatory = $true)][string]$OutDir
)

$Deck = (Resolve-Path $Deck).Path
if (Test-Path $OutDir) { Remove-Item "$OutDir\*.png" -Force -ErrorAction SilentlyContinue }
else { New-Item -ItemType Directory -Path $OutDir | Out-Null }
$OutDir = (Resolve-Path $OutDir).Path

$ppt = New-Object -ComObject PowerPoint.Application
try {
    # 12 = ppOpenAndRepair-free read-only open, windowless
    $deckObj = $ppt.Presentations.Open($Deck, $true, $false, $false)
    $deckObj.SaveCopyAs($OutDir + "\slide.png", 18)   # 18 = ppSaveAsPNG
    $count = $deckObj.Slides.Count
    $deckObj.Close()
    Write-Output "exported $count slides to $OutDir"
}
finally {
    $ppt.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($ppt) | Out-Null
}
