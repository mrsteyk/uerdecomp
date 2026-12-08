# Unresolved Hashed Symbols in `scp_cb_uer_1111`

Out of **1,577** `evil_hash`-obfuscated symbols in `../scp_cb_uer_1111`:
- **365 / 365** (`100.0%`) foreign runtime symbols (`rtSym`) are resolved.
- **100.0%** of arrays (`_a*`) and types (`_t*`) are resolved.
- **1,198 / 1,212** (`98.8%`) local symbols are resolved (`known_table.inl`, **2,195** total entries).
- **14** local symbols (**9 functions**, **5 global variables**, of which 2 globals have 0 IR references) remain unmatched by exact hash preimage. All 14 are listed in `cuda/uer_unknowns.txt`.

Each entry below records its encoded symbol name, decoded `u32` `evil_hash`, RVA, source-order neighbors, callers/references, and exact IR-verified behavior.

---

## Unmatched Functions (9)

### 1. `_fEXF822208` (`819822208` / `0x30DD7E80`) @ `0x0008C8D0`
- **Signature**: `1` arg (`pop_sz = 4`, entity handle `pivot%`), 33 IR nodes.
- **Source neighbors**: after `lightfov`, `lightcastshadows`, `lightscattering`; before `loadinputeffect`, `loadshadeeffect`.
- **References**: Passed as callback pointer to `EntityDestructor(dl\pivot, _fEXF822208)` inside `createlight`.
- **Behavior**: Calls `finddynamiclight(arg0)`; if non-null, calls `Delete` (`__bbObjDelete`) on the `dynamiclight` instance. This is the 5th and only remaining `EntityDestructor` callback (the other four are `particledestructor`, `devilparticledestructor`, `instancebasedestructor`, `decaldestructor`).

### 2. `_fX0Z8F04D04` (`1038904704` / `0x3DEC6D80`) @ `0x00083440`
- **Signature**: `0` args (`pop_sz = 0`), 22 IR nodes.
- **Source neighbors**: after `setcamerarenderinterval`, `settextureanisotropic`, `setlightingquality`; before `createeffecthash`, `updateeffecthash`, `isanyeffectschanged`.
- **Callers**: `loadentities` (before `deinitmainmenuassets`), `updatemainmenu` (after toggling `opt\0x88`), `updatemenu` (after toggling `opt\0x88`).
- **Behavior**: Calls `TextureAnisotropic(opt\0xB0)` followed by `TextureDivisor(opt\0x20)` to apply global DX9 texture filtering and downscale divisor settings.

### 3. `_fTX0B44ZFXDZ` (`3240528123` / `0xC12688FB`) @ `0x00091E80`
- **Signature**: `0` args (`pop_sz = 0`), 26 IR nodes.
- **Source neighbors**: after `copyinstancebase`, `findinstancebase`, `removeinstancebase`; before `instancebasedestructor`, `copyinstanced`, `makeinstancechildren`.
- **Callers**: `nullgame` (right before `freeblur`).
- **Behavior**: Iterates `For ib.InstanceBase = Each InstanceBase` and calls `removeinstancebase(ib)` on each entry to tear down all instanced mesh bases on game reset.

### 4. `_fTXZDB8BD842` (`2919109454` / `0xADFE134E`) @ `0x000921F0`
- **Signature**: `1` arg (`pop_sz = 4`, source entity handle), returns pivot handle, 20 IR nodes.
- **Source neighbors**: after `instancebasedestructor`, `copyinstanced`, `makeinstancechildren`; before `createprop`, `updateprops`, `removeprop`.
- **Callers**: `loaddoors` (10×), `createitemtemplate`, `findinstancebase`, `placeforest`, `placemapcreatorforest`, `finddecalbase`.
- **Behavior**: Allocates a hidden instanced pivot wrapper:
  ```blitzbasic
  Local piv = CreatePivot(0)
  EntityInstance(piv, arg0)
  HideEntity(piv)
  Return piv
  ```

### 5. `_fTBBDZ6D2DX` (`3737600025` / `0xDEC6D2D9`) @ `0x000A7E10`
- **Signature**: `1` arg (`pop_sz = 4`, `Doors` object handle), 290 IR nodes.
- **Source neighbors**: after `createdoor`, `updatedoorinstances`; before `_fTX8ZBBX426B`, `updatedoors`.
- **Callers**: `fillroom` (4×), `createmap`, `updatenpctype106`, `updateevent_cont2_500_1499`, `loadgame`, `loadgamequick`.
- **Behavior**: If door corrosion flag `d\0x74` is 0, switches `d\obj`, `d\obj2`, and `d\frameobj` entity instances to the corroded child meshes from `_vd_i` based on door type (`d\0x28`), using `CountChildren`/`GetChild`/`EntityInstance`, and marks `d\0x74 = 1`.

### 6. `_fTX8ZBBX426B` (`2459453031` / `0x92984667`) @ `0x000A8370`
- **Signature**: `2` args (`pop_sz = 8`, `Doors` object handle and `y#` float), 270 IR nodes.
- **Source neighbors**: after `updatedoorinstances`, `_fTBBDZ6D2DX`; before `updatedoors`, `updateelevatorpanel`.
- **Callers**: `loadgamequick`, `updateevent_cont2_1123` (4×).
- **Behavior**: Repositions a door's `obj`, `obj2`, `frameobj` to `(EntityX, y#, EntityZ)` and its button entities to `(EntityX, y# + 0.7, EntityZ)` while preserving X/Z coordinates, calling `ResetEntity` on each moved entity.

### 7. `_fT80F88246X` (`3485084835` / `0xCFBA2CA3`) @ `0x000BF560`
- **Signature**: `1` arg (`pop_sz = 4`, texture path string `$`), returns integer `0..5`, 115 IR nodes.
- **Source neighbors**: after `timecheckpointmonitors`; before `createscreen`, `updatescreens`, `removescreen`.
- **Callers**: `createscreen`.
- **Behavior**: Classifies a screen texture filename into an animation/type ID:
  - `0` if `Instr(path$, "chatscreen")`
  - `1` for `"screen_attention.png"`
  - `2` for `"screen_009_warning.png"`
  - `3` for `"screen_error.png"`
  - `4` for `"screen_logo.png"`
  - `5` otherwise.

### 8. `_fT6ZBXBXD0F` (`3659815587` / `0xDA245AA3`) @ `0x001411E0`
- **Signature**: `0` args (`pop_sz = 0`), 590 IR nodes.
- **Source neighbors**: after `setdoorvisibility`, `isroomvisible`, `updaterooms`; before `getadjacentlist`, `isroominlist`, `addroomtolist`.
- **Callers**: `rendergame` (first call after `catcherrors`).
- **Behavior**: Per-frame room visibility/culling pass. Checks player bounding box via `isinsidebox`, resets `visiblecount`, populates `visiblerooms` via `addroomtolist`/`isroominlist`/`getadjacentlist` + `EntityInView`, updates `opttimer`, and toggles room colliders and doors via `showroomscoll`/`hideroomscoll`/`showroomsnocoll`/`showroomdoors`/`hideroomdoors`.

### 9. `_fTX24284D0DB` (`3052120221` / `0xB5EBA89D`) @ `0x00269920`
- **Signature**: `1` arg (`pop_sz = 4`, `Events` object handle), 354 IR nodes.
- **Source neighbors**: after `updateevent_dimension_106`; before `removedummy1499_1`, `updateevent_dimension_1499`.
- **Callers**: `updateevents` (case `_21698` for `EventID = 0x4F`), `updateendings`, `updatedimension106`.
- **Behavior**: Cleans up Dimension 1499 when the player is outside it: hides chunks/entities/rooms (`hidechunks`, `hideentity`, `hideroomsnocoll`), stops/frees event sounds & streams (`stopchannel`, `stopstream_strict`, `freesound_strict`), and removes `NPCtype1499_1` and `dummy1499_1` instances (`removenpc`, `removedummy1499_1`).

---

## Unmatched Global Variables (5)

### 10. `_vYB0Z0X460` (`250301460` / `0x0EEB4C14`) @ `0x0039DA5C`
- **Data neighbors**: after `subtitlesinit`, `itemamount`, `maxitemamount`, `lastitemid`; right before `selecteditem`, `closestitem`, `otheropen`.
- **Behavior**: `Items` object handle storing the currently viewed/selected document or sub-item inside an open clipboard/wallet container in `updateuseitem`.

### 11. `_vT20062XD4F8` (`2288749798` / `0x886B8CE6`) @ `0x0039E02C`
- **Data neighbors**: right after `escapetimer`, `escapesecondstimer`, `breachtime`; before `i_009`, `i_005`, `i_035`.
- **Behavior**: Integer cache (initialized to `-1` in `__MAIN`) of the previous wall-clock hour-hand angle derived from `breachtime` inside `updateprops`, used to skip redundant clock-hand entity rotations.

### 12. `_vTXZX48ZB0D` (`4163483789` / `0xF829B88D`) @ `0x0039DC48`
- **Data neighbors**: after `envblendfactor`, `lighting_type`, `globalenvironmentmap`, `blendenvironmentmap`; before `missingtexture`, `lightvolume`, `templightvolume`.
- **Behavior**: Float constant initialized in `__MAIN` to `Tan(45.0)` (`0x42340000`) and multiplied by light range in `processlight` to scale `deferredcone` during cubemap shadow passes.

### 13. `_vX64BF4X6BD` (`1645941657` / `0x621B1399`) @ `0x0039DBE4`
- **Data neighbors**: between `deferredshadowmap` and `deferredcamera`.
- **Behavior**: Unreferenced global variable (`0` IR references in `scp_cb_uer_1111`); leftover declaration in the deferred rendering globals block.

### 14. `_vXB6DB2DF6` (`156752796` / `0x0957DB9C`) @ `0x0039DC0C`
- **Data neighbors**: between `shadowsfade` and `tempcolortexture`.
- **Behavior**: Unreferenced global variable (`0` IR references in `scp_cb_uer_1111`); leftover declaration in the deferred rendering globals block. (Note: `gbufferblur` hashes to `156752796`, but cannot be confirmed from IR since the variable is never accessed.)
