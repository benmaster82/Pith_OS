"""Create a GRUB hybrid BIOS/UEFI ISO, also bootable as a raw USB disk image.

GRUB shows the Pithos mark and reads the boot bundle in page-aligned pieces,
switching to the next frame of a loading bar after each one; the kernel joins
the pieces, which GRUB places one after another. With --server-kernel a themed
menu offers the chat and an API server entry sharing one copy of the bundle."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

PIECES = 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--options", default="mode=chat tokens=64 context=2048 threads=6")
    parser.add_argument("--title", default="LFM2.5 BF16", help="GRUB menu entry")
    parser.add_argument("--license", type=Path, action="append", default=[],
                        help="additional license file copied next to the kernel")
    parser.add_argument("--server-kernel", type=Path, help="kernel of a second, API server entry")
    parser.add_argument("--server-options", default="mode=chat tokens=1024 context=8192 threads=6 port=8080")
    parser.add_argument("--server-title", default="Pithos CORE - API server (UEFI, Ethernet)")
    parser.add_argument("--timeout", type=int, default=10, help="menu seconds when there are two entries")
    parser.add_argument("--subtitle", default="LFM3-1.7B \u00b7 Q4_K_M", help="model line under the mark")
    args = parser.parse_args()
    for title in (args.title, args.server_title):
        if not re.fullmatch(r"[A-Za-z0-9 ._()+,-]+", title):
            parser.error("Titles may contain letters, digits, spaces and ._()+,-")
    if not 0 <= args.timeout <= 300:
        parser.error("Require 0 <= timeout <= 300")
    option = (r"(?:mode=(?:chat|ids|text)|(?:tokens|context|threads|port)=[0-9]+|keymap=[a-z]{2}"
              r"|apikey=[A-Za-z0-9._-]{1,120}|ip=[0-9]{1,3}(?:\.[0-9]{1,3}){3})")
    for text in [args.options] + ([args.server_options] if args.server_kernel else []):
        if not re.fullmatch(rf"{option}(?: {option})*", text):
            parser.error("Options must contain only mode, tokens, context, threads, keymap, port, apikey and ip")
        options = dict(part.split("=", 1) for part in text.split())
        if not 1 <= int(options.get("tokens", 32)) <= int(options.get("context", 2048)) <= 32768:
            parser.error("Require 1 <= tokens <= context <= 32768")
        if not 1 <= int(options.get("threads", 6)) <= 16:
            parser.error("Require 1 <= threads <= 16")
        if not 1 <= int(options.get("port", 8080)) <= 65535:
            parser.error("Require 1 <= port <= 65535")
    output = args.output.resolve()
    if output in (args.kernel.resolve(), args.bundle.resolve()):
        parser.error("Output must differ from kernel and bundle")
    for platform in ("i386-pc", "x86_64-efi"):
        if not Path("/usr/lib/grub", platform).is_dir():
            parser.error(f"Missing GRUB platform: {platform}")
    for kernel in [args.kernel] + ([args.server_kernel] if args.server_kernel else []):
        subprocess.run(["grub-file", "--is-x86-multiboot2", str(kernel)], check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lfm-image-") as directory:
        directory = Path(directory)
        root = directory / "root"
        boot = root / "boot"
        (boot / "grub").mkdir(parents=True)
        files = [(args.kernel, "lfm-os.elf"), (Path("os/FONT-LICENSE.txt"), "FONT-LICENSE.txt")]
        files += [(path, path.name) for path in args.license]
        if args.server_kernel:
            files.append((args.server_kernel, "lfm-os-net.elf"))
        for source, name in files:
            try:
                os.link(source, boot / name)
            except OSError:
                shutil.copyfile(source, boot / name)
        # Page-aligned pieces: GRUB loads each right after the previous one.
        size = args.bundle.stat().st_size
        piece = (size // PIECES + 4095) // 4096 * 4096
        with args.bundle.open("rb") as source:
            index = 0
            while True:
                data = source.read(piece)
                if not data:
                    break
                (boot / f"model.{index:02d}").write_bytes(data)
                index += 1
        pieces = index
        theme = boot / "grub/theme"
        subprocess.run([sys.executable, "os/boot_screens.py", "os/assets/pithos-mark.png", str(theme),
                        "--subtitle", args.subtitle, "--frames", str(pieces)], check=True)
        font = "DejaVu Sans Regular 18"
        try:
            subprocess.run(["grub-mkfont", "-s", "18", "-o", str(theme / "dejavu.pf2"),
                            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"], check=True)
        except (OSError, subprocess.CalledProcessError):
            font = "Unifont Regular 16"
            (theme / "theme.txt").write_text((theme / "theme.txt").read_text().replace(
                "DejaVu Sans Regular 18", font))

        def entry(title, kernel, options):
            # clear repaints the terminal, so each new background shows at once.
            lines = [f'menuentry "{title}" {{', '  background_image /boot/grub/theme/load-00.png', '  clear',
                     f'  multiboot2 /boot/{kernel} {options}']
            for index in range(pieces):
                lines.append(f'  module2 /boot/model.{index:02d}')
                lines.append(f'  background_image /boot/grub/theme/load-{index + 1:02d}.png')
                lines.append('  clear')
            return "\n".join(lines + ["  boot", "}", ""])

        config = (f'set timeout={args.timeout if args.server_kernel else 0}\nset default=0\n'
                  'insmod all_video\ninsmod gfxterm\ninsmod gfxmenu\ninsmod png\n'
                  'set gfxmode=1024x768x32,auto\nset gfxpayload=keep\n'
                  'loadfont /boot/grub/fonts/unicode.pf2\nloadfont /boot/grub/theme/dejavu.pf2\n'
                  'terminal_output gfxterm\nset theme=/boot/grub/theme/theme.txt\n'
                  'background_image /boot/grub/theme/menu.png\n')
        config += entry(args.title, "lfm-os.elf", args.options)
        if args.server_kernel:
            config += entry(args.server_title, "lfm-os-net.elf", args.server_options)
        (boot / "grub/grub.cfg").write_text(config)
        temporary = directory / "image.iso"
        subprocess.run(["grub-mkrescue", "-o", str(temporary), str(root)], check=True)
        # Build on the native filesystem; copying in large blocks is much faster
        # than issuing the ISO writer's small writes through a Windows mount.
        destination = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
                destination = Path(stream.name)
                with temporary.open("rb") as source:
                    shutil.copyfileobj(source, stream, 1024 * 1024)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(destination, output)
            destination = None
        finally:
            if destination is not None:
                destination.unlink(missing_ok=True)
    print(f"BIOS/UEFI hybrid image: {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
