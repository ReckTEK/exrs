# ReckTEK fork of exrs

Upstream: https://github.com/johannesvollmer/exrs (the `exr` crate 1.74). Patches stay in this fork; Tessera uses it through `[patch.crates-io]`
and reads files through `exr::block`.

* **One transform kernel for the lossy DWAA and DWAB files, and the maths from the `libm` crate**, so a file decodes to the same floats on every
  processor and platform (Windows, Linux and wasm32). See the commit "One DWA transform kernel on every target, and the libm crate for the maths".
* **Subsampled channels are read.** A scanline file may keep a channel (the chroma of a luminance-chroma file, `RY` and `BY`) for every
  second pixel of every second row.
  * `ChannelDescription::validate` no longer refuses a sampling other than 1 by 1 (it still checks that the sampling divides the data window).
  * `ChannelList::block_byte_size(top, size)` gives the bytes of a block with each channel keeping only the rows and columns its sampling allows.
    The decompression size check (`Compression::decompress_image_section_from_le`), `UncompressedBlock::compress_to_chunk`,
    `collect_block_data_from_lines` and the debug assertions of PIZ and B44 use it instead of `bytes_per_pixel * area`.
  * `LineIndex::lines_in_block` skips the rows a channel does not store and gives the shorter `sample_count` of the rows it does (the FIXME
    "what about sub sampling" in `src/block/lines.rs`).
  * B44 and B44A counted a subsampled channel's samples four times over (`samples_per_pixel` was the sampling area on top of a resolution that
    already divides by the sampling), so a B44 file with subsampled chroma was cut at the wrong place. The factor is 1.
  * The image types of `exr::image` hold one sample per pixel. `ReadImage::from_chunks` refuses a file with subsampled channels with
    `NotSupported`, as the crate did before; the block reader is the way to read them.
* **Not changed:** the writer. Nothing writes subsampled channels.

Tested against OpenEXR 3.5.3: Tessera's chroma filter on top of these block lines gives the same half floats as `Imf::RgbaInputFile` for all six
subsampled files of the OpenEXR test images (PIZ and B44). See `crates/tessera-formats/src/exr/chroma.rs` and `oracle/src/exrrgba2raw.cpp` in the
Tessera repository.
