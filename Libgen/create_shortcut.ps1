$WshShell = New-Object -ComObject WScript.Shell
$Shortcut = $WshShell.CreateShortcut("$HOME\Desktop\Book Breaker.lnk")
$Shortcut.TargetPath = "c:\Users\steve\Documents\Python School\2_Operational_Support\Book_Breaker_and_Analysis_Engine\Libgen\Book Breaker.bat"
$Shortcut.WorkingDirectory = "c:\Users\steve\Documents\Python School\2_Operational_Support\Book_Breaker_and_Analysis_Engine\Libgen"
$Shortcut.IconLocation = "c:\Users\steve\Documents\Python School\2_Operational_Support\Book_Breaker_and_Analysis_Engine\Libgen\icon.ico"
$Shortcut.Save()
