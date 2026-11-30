def test_run_command_resolves_program_with_which():
    from unittest.mock import patch
    from tools.download_sample import run_command
    with patch("tools.download_sample.shutil.which", return_value=r"C:\sdk\gcloud.cmd"), \
         patch("tools.download_sample.subprocess.run") as mock_run:
        run_command(["gcloud", "storage", "cp"], capture_output=True)
    assert mock_run.call_args.args[0] == [r"C:\sdk\gcloud.cmd", "storage", "cp"]


def test_run_command_keeps_name_when_not_found():
    from unittest.mock import patch
    from tools.download_sample import run_command
    with patch("tools.download_sample.shutil.which", return_value=None), \
         patch("tools.download_sample.subprocess.run") as mock_run:
        run_command(["gcloud", "x"])
    assert mock_run.call_args.args[0] == ["gcloud", "x"]