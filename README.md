# Getting an RTX 5060 Ti to work inside a Proxmox VM

NVIDIA does not want you to do this. Their consumer Blackwell driver checks whether it is running inside a virtual machine and refuses to start if it is. You get `nvidia-smi: No devices were found` and a kernel log full of `osVerifySystemEnvironment failed`. The GPU is right there, passed through, showing a picture on the monitor, and the driver still pretends it does not exist.

I spent the better part of a day fighting this. It works now. This is what actually moved the needle and what was a waste of time, so you can skip the waste.

## The box

- AMD Ryzen 5 5500GT, Gigabyte B550M
- RTX 5060 Ti 16GB (Blackwell GB206, PCI `10de:2d04`)
- Proxmox VE 8.2.7
- Guest: Pop!_OS 22.04 (I tried Ubuntu 24.04 first; the OS turned out not to matter)

The goal was a Linux VM I could SSH into and run PyTorch on, with the GPU doing the math.

## The wall

Once the GPU is bound to the VM, the driver loads, finds the card, and then bails:

```
NVRM: GPU0 RmInitAdapter: osVerifySystemEnvironment failed, bailing!
NVRM: GPU 0000:01:00.0: RmInitAdapter failed! (0x11:0x45:2268)
```

That `osVerifySystemEnvironment` is the hypervisor check. The card itself is fine. The driver just looked around, decided it was in a VM, and quit.

## Things I tried that did nothing

I want to list these because every guide online suggests them and for a Blackwell card they are not enough on their own:

- `cpu: host,hidden=1` plus `kvm=off`. This was the classic Code 43 fix for older cards. Necessary but not sufficient here.
- SMBIOS spoofing.
- Swapping the guest driver between 580-open and 595-open. Same failure, the error code just shifted from `2134` to `2268`.
- The vBIOS firmware update NVIDIA ships for the 5060 Ti. I ran it from Windows. People online swore it was the missing piece. It changed nothing for the VM check, though it is still worth doing for other reasons.
- Toggling ROMBar on and off.

I bring these up because I burned hours on them one at a time, rebooting between each, convinced the next one would be it. None of them was the fix by itself.

## What actually worked

Two changes did the real work, and a few others had to be in place for them to count.

**Drop `iommu=pt` from the host kernel command line.** This was the big one. Blackwell cards ask the IOMMU for a 1:1 identity mapping through a flag in their PCIe config space. With `iommu=pt`, the kernel sets up passthrough mapping that conflicts with what the card wants, and initialization dies. I went from `amd_iommu=on iommu=pt` to plain `amd_iommu=on` and that alone got me past most of the failure.

**Hide the hypervisor properly, including the `-hypervisor` CPU flag.** `kvm=off` is not the same thing. The `-hypervisor` flag strips the hypervisor-present bit out of the CPUID leaf entirely, which is what the driver was actually sniffing for. Paired with a fake Hyper-V vendor ID, the guest stops looking like a VM from the inside.

The supporting cast that had to be there too:

- Host kernel 6.14. The stock 6.8 that ships with Proxmox 8 is too old to have the VFIO patches Blackwell needs. I pinned 6.14.11.
- `clearcpuid=514` on the guest kernel command line, which masks the hypervisor flag from the guest's point of view.
- `NVreg_OpenRmEnableUnsupportedGpus=1` in the guest's modprobe config.
- `rombar=0` on the passthrough device.

Here is the host-side VM config that ended up working:

```
cpu: host,hidden=1,flags=+pcid
args: -cpu host,kvm=off,hv_vendor_id=proxmox1234,hv_vapic,hv_time,hv_reset,hv_vpindex,hv_runtime,hv_synic,hv_stimer,hv_relaxed,-hypervisor
machine: q35
bios: ovmf
vga: none
hostpci0: 0000:01:00,pcie=1,x-vga=1,rombar=0
```

Host kernel command line:

```
amd_iommu=on pcie_aspm=off pcie_port_pm=off vfio-pci.disable_idle_d3=1
```

Guest side, inside the VM:

```
# /etc/modprobe.d/nvidia-unsupported.conf
options nvidia NVreg_OpenRmEnableUnsupportedGpus=1

# /etc/modprobe.d/nvidia-modeset.conf
options nvidia-drm modeset=0
```

And `clearcpuid=514` added to the guest kernel options.

After all of that, `nvidia-smi` inside the VM finally showed the card, and it survived a reboot of the VM without needing to power-cycle the whole host. That last part matters because Blackwell has a separate reset bug that can wedge the card after a VM stops. Mine behaves, but yours might not.

## A few things that bit me along the way

**Pop!_OS does not use GRUB.** It uses systemd-boot with kernelstub. So `clearcpuid=514` does not go in `/etc/default/grub`, it goes in with `sudo kernelstub -a "clearcpuid=514"`. I stared at an unchanged `/proc/cmdline` for a while before that clicked.

**An IP conflict that looked like a dead network.** The VM grabbed an address over DHCP that another device on my LAN already had. From the host it looked like the VM simply was not reachable. Setting a static address it had to itself fixed it.

**A LUKS prompt that looked like a boot hang.** I let the installer encrypt the disk. With `vga: none` the unlock prompt only appears on the physical monitor, so over SSH the VM looked like it was hanging at boot every time. It was just sitting there waiting for a password I could not see. I added a keyfile to a LUKS slot and baked it into the initramfs so it unlocks itself at boot. The disk is still encrypted at rest and the original passphrase still works, but it no longer blocks a headless boot. The tradeoff is that the key lives on the unencrypted boot partition, so this protects a stolen disk image less than a typed password would. For a homelab box I am fine with that.

## Does it actually compute

`nvidia-smi` showing the card is not the same as PyTorch using it. For Blackwell you need the CUDA 12.8 build, because the card is `sm_120` and older wheels do not have kernels for it:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Then the check that counts:

```python
import torch
print(torch.cuda.is_available())          # True
print(torch.cuda.get_device_name(0))      # NVIDIA GeForce RTX 5060 Ti
print(torch.cuda.get_device_capability(0))# (12, 0)
print(torch.cuda.get_arch_list())         # includes sm_120
x = torch.randn(4096, 4096, device="cuda")
print((x @ x).sum())
```

`sm_120` showing up in the arch list is the tell that PyTorch has real Blackwell kernels rather than limping along on forward compatibility. The matmul runs on the GPU. That was the whole point.

## One warning

Do not jump to Proxmox 9. It ships kernel 6.17, which added a new IOMMU check that rejects Blackwell cards again with a "firmware has requested a 1:1 IOMMU mapping" error, and getting around that needs a patched kernel. Kernel 6.14 on Proxmox 8 is the sweet spot. I am staying put.
