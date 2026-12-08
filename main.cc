#include <cstddef>
#include <cstdint>

#include <cstdlib>
#include <cstdio>

#include <cstring>

//-

#include <ios>
#include <span>
#include <unordered_map>
#include <vector>
#include <string>
#include <fstream>
#include <print>
#include <algorithm>
#include <unordered_set>

#include "Zydis.h"

std::vector<uint8_t>
read_whole_file(const char* name)
{
    std::ifstream f(name, std::ios::in | std::ios::binary | std::ios::ate);
    auto pos = f.tellg();
    f.seekg(0, std::ios::beg);

    std::vector<uint8_t> ret((size_t)pos);
    f.read((char*)ret.data(), ret.size());

    return ret;
}

//~

#include "known_table.hh"

uint32_t evil_hash(std::string_view name)
{
    int32_t hash = 0;
    for(size_t i = 0; i < name.length(); ++i)
    {
        // Assembly does sign extend.
        int32_t a = 1025 * (hash + (int32_t)(char)name[i]);
        hash = (a>>6) ^ a;
    }
    int32_t a = 9 * hash;
    hash = (a>>11) ^ a;
    hash = 32769 * hash;

    return (uint32_t)hash;
}

std::string evil_hash_to_str(uint32_t hash)
{
    char buf[16];
    int32_t sh = (int32_t)hash;
    int32_t n = sh;
    if (sh < 0)
    {
        // Negative
        n = -sh;
    }
    char* c = buf + sizeof(buf);
    do
    {
        c--;
        c[0] = '0' + (n%10);
        n /= 10;
    } while(n);
    if (sh < 0)
    {
        c--;
        c[0] = '-';
    }
    size_t slen = buf + sizeof(buf) - c;
    for (size_t i = 0; i < slen; ++i)
    {
        if (i == 0 || (c[i] & 1) != 0)
        {
            c[i] = (c[i]%26) + 'A';
        }
    }
    return std::string(c, slen);
}

uint32_t
evil_hash_str_back(std::string_view ehs)
{
    bool neg = ehs[0] == 'T';
    int32_t sh = 0;
    for (size_t i = neg ? 1 : 0; i < ehs.length(); ++i)
    {
        char c = ehs[i];
        if (c >= '0' && c <= '9')
        {
            sh *= 10;
            sh += c - '0';
        }
        else {
            int n = 0;
            switch(c)
            {
                case 'W': n = 0; break;
                case 'X': n = 1; break;
                case 'Y': n = 2; break;
                case 'Z': n = 3; break;
                case 'A': n = 4; break;
                case 'B': n = 5; break;
                case 'C': n = 6; break;
                case 'D': n = 7; break;
                case 'E': n = 8; break;
                case 'F': n = 9; break;
                default:
                    std::print("\n--- WTF {} ---\n\n", c);
                    break;
            }

            sh *= 10;
            sh += n;
        }
    }

    if (neg)
    {
        sh = -sh;
    }
    return (uint32_t)sh;
}

bool
evil_hash_str_valid(std::string_view s)
{
    if (s.length() > 11) return false;
    for (size_t i = 0; i < s.length(); ++i)
    {
        if (i == 0 && s[i] == 'T') continue;
        // if (i != 0 && s[i] == 'T') return false;

        if (s[i] >= '0' && s[i] <= '9') continue;
        if (s[i] >= 'A' && s[i] <= 'F') continue;
        if (s[i] >= 'W' && s[i] <= 'Z') continue;

        return false;
    }

    return true;
}

struct Symbol
{
    std::string_view name;
    uint32_t rva;
};

struct Relocation
{
    std::string_view symbol_name;
    uint32_t rva;
};

size_t
read_symbol(const uint8_t* d, Symbol* sym)
{
    auto cur = d;

    auto s = cur;
    for(;cur[0] != 0; cur++);
    sym->name = std::string_view((const char*)s, (const char*)cur);
    cur++;
    sym->rva = *(uint32_t*)cur;
    cur += 4;

    return cur - d;
}

struct TypedRelocation
{
    Relocation r;
    bool foreign;
    bool relative;
};

struct DisassembledInstruction
{
    size_t offset;
    ZydisDecodedInstruction instruction;
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT];
};

bool
is_cond_jmp(ZydisMnemonic mnemonic)
{
    return mnemonic != ZYDIS_MNEMONIC_JMP && mnemonic >= ZYDIS_MNEMONIC_JB && mnemonic <= ZYDIS_MNEMONIC_JZ;
}

bool
is_setc(ZydisMnemonic mnemonic)
{
    return mnemonic >= ZYDIS_MNEMONIC_SETB && mnemonic <= ZYDIS_MNEMONIC_SETZ;
}

//-

/// Original enum was { EAX = 1, ECX, EDX, EDI, ESI, EBX };
enum class EIRReg
{
    INVALID,

    EAX,
    EBX,
    ECX,
    EDX,
    EDI,
    ESI,

    // ergh???
};

std::string_view
EIRReg_to_string(const EIRReg& reg)
{
    switch(reg)
    {
        using enum EIRReg;
        case INVALID:
        // default:
            return "INVALID";

        case EAX: return "EAX";
        case EBX: return "EBX";
        case ECX: return "ECX";
        case EDX: return "EDX";
        case EDI: return "EDI";
        case ESI: return "ESI";
    }

    assert(false);
    return "INVALID_REG_ENUM_VALUE";
}

EIRReg
zydis_reg_to_ir(ZydisRegister reg)
{
    switch (reg)
    {
        case ZYDIS_REGISTER_EAX: return EIRReg::EAX;
        case ZYDIS_REGISTER_EBX: return EIRReg::EBX;
        case ZYDIS_REGISTER_ECX: return EIRReg::ECX;
        case ZYDIS_REGISTER_EDX: return EIRReg::EDX;
        case ZYDIS_REGISTER_EDI: return EIRReg::EDI;
        case ZYDIS_REGISTER_ESI: return EIRReg::ESI;

        default: std::print("zydis_reg_to_ir INVALID REG {}\n", ZydisRegisterGetString(reg)); return EIRReg::INVALID;
    }
}

enum class EIROperand
{
    INVALID,

    /// [ESP+off] based memory
    ARG,
    /// [EBP-off] based memory
    LOCAL,

    /// A symbol
    GLOBAL,
    /// Dereference global
    GLOBAL_DEREF,

    /// Native machine register
    REGISTER,
    /// Pointer by register, offset must be ZERO!
    REGISTER_PTR,
    /// Constant value aka Immediate
    CONSTANT,
};

// struct IROperand_RegPtr
// {
//     int reg;
//     int off;
// };

struct IROperand
{
    EIROperand typ;
    union {
        /// For ARG/LOCAL
        int stack_off;

        /// For Symbol, specifies a relocation
        std::string_view symbol_name;
        // int symbol_index;

        /// Register index
        EIRReg reg;

        uint32_t constant;
    };
};

struct IR_Call
{
    std::string_view symbol_name;
    // int num_args;
    bool foreign;
};

enum class EIR_Cond
{
    INVALID,

    EQ,
    NE,
    LT,
    GT,
    LE,
    GE,
};

std::string_view
EIR_Cond_to_string(const EIR_Cond& cond)
{
    switch(cond)
    {
        using enum EIR_Cond;
        case INVALID:
            assert(!false && "Cond invalid");
            return "COND_INVALID";
        default:
            assert(!false && "Invalid enum value");
            return "COND_INVALID_ENUM_VALUE";

        case EQ: return "EQ";
        case NE: return "NE";
        case LT: return "LT";
        case GT: return "GT";
        case LE: return "LE";
        case GE: return "GE";
    }
}

struct IR_JCC
{
    EIR_Cond cond;
    std::string_view symbol_name;
};

struct IR_JumpC
{
    std::string_view symbol_name;
    EIRReg reg;
    // t ? JNZ(True) : JZ(False)
    bool t;
};

/// SETCC w/ movzx eax, al
struct IR_SetEAX
{
    EIR_Cond cond;
};

/// Move register into/out of EBP
struct IR_PushPopReg
{
    EIRReg reg;

    /// Must be negated for proper EBP offset
    int32_t off;
};

// struct IR_MoveReg
// {
//     EIRReg reg_from;
//     EIRReg reg_to;
// };

struct IR_SwapReg
{
    EIRReg r1;
    EIRReg r2;
};

// struct IR_RegConst
// {
//     EIRReg reg;
//     uint32_t value;
// };

// struct IR_RegGlobal
// {
//     EIRReg reg;
//     std::string_view symbol_name;
// };

// struct IR_RegMem
// {
//     EIRReg reg;
//     std::string_view symbol_name;
// };

// struct IR_RegMemReg
// {
//     EIRReg reg_to;
//     EIRReg reg_ptr;
// };

struct IR_RegStack
{
    EIRReg reg;
    int32_t disp;
};

struct IR_MoveGeneric
{
    IROperand op_to;
    IROperand op_from;
};

struct IR_JumpGE
{
    EIRReg r1;
    EIRReg r2;
};

enum class EIR_Node
{
    /// Enter function (multiple instructions)
    Enter,
    /// Leave function (multiple instructions)
    Leave,

    /// Make a call (can be foreign or local)
    Call,
    /// A weird call...
    CallEAX,
    /// Jump to **local** symbol_name (1 instruction)
    Jump,
    /// Jump conditional to **local** symbol_name (2 instruction)
    JumpC,
    /// Jump conditional (1 instruction)
    JCC,

    /// Compare cmp_operands (1 instruction)
    CMP,
    /// Sets EAX to 0/1 based on condition (multiple instructions)
    SetEAX,

    /// ESP fixup for STDCALL (1 instruction)
    FIX_ESP,

    /// Move register into EBP (1 instruction)
    PushReg,
    /// Move register out of EBP (1 instruction)
    PopReg,

    MoveGeneric,

    /// Swap r1, r2 (1 instruction) INTERNAL
    SwapReg,

    /// Lea [EBP-off] into register (1 instruction) reg_stack
    RegLeaLocal,
    /// Lea [ESP+off] into register (1 instruction) reg_stack
    RegLeaArg,

    /// Used only for array bounds check...
    IR_JUMPGE,


    // --- FLOAT BULLSHIT ---

    /// FISTP (3 instructions)
    IR_CAST,
    /// FILD (3 instructions)
    IR_FCAST,
    /// FLD (3 instructions)
    _LOAD_FLOAT,
    /// FSTP (3 instructions)
    _FLOAT_TO_REG,
    /// SetEAX but float (5 instructions) uses set_eax.
    FSetEAX,
    /// -1/0/1 based on sign of float.
    IR_FSGN,
};

struct IR_Node
{
    EIR_Node typ;

    /// How many symbols does this Node define.
    int sym_def_len;
    /// Start of symbol definitions (if any).
    int sym_def_start;

    // maybe remove this one time?
    uint32_t offset;

    union {
        /// For Enter
        int32_t max_frame;
        /// For Leave
        uint32_t pop_sz;

        // For IR_CAST/IR_FCAST/_LOAD_FLOAT/_FLOAT_TO_REG
        EIRReg reg;

        IR_Call call;

        IR_JCC jcc;
        IR_JumpC jumpc;

        IROperand cmp_operands[2];
        IR_SetEAX set_eax;

        /// For fix ESP, tells stack delta
        int32_t fix_esp;

        /// Move register into/out of EBP
        IR_PushPopReg push_pop_reg;
        /// Move reg, reg
        // IR_MoveReg move_reg;

        /// Swap r1, r2
        IR_SwapReg swap_reg;

        // IR_RegConst reg_const;
        // IR_RegGlobal reg_global;
        // IR_RegMem reg_mem;
        // IR_RegMemReg reg_mem_reg;

        // Used for LEA's
        IR_RegStack reg_stack;

        IR_MoveGeneric move_generic;

        /// For values that only use symbol name
        std::string_view symbol_name;
        // int symbol_index;

        IR_JumpGE jumpge;
    };
};

bool
IR_Node_uses_symbols(const IR_Node& ir_node)
{
    switch (ir_node.typ)
    {
        case EIR_Node::Enter: return false;
        case EIR_Node::Leave: return false;
        case EIR_Node::FIX_ESP: return false;

        case EIR_Node::IR_JUMPGE: return true;
        case EIR_Node::Call: return true;
        case EIR_Node::CallEAX: return false;
        case EIR_Node::Jump: return true;
        case EIR_Node::JumpC: return true;
        case EIR_Node::JCC: return true;

        case EIR_Node::SetEAX: return false;

        case EIR_Node::PushReg: return false;
        case EIR_Node::PopReg: return false;

        case EIR_Node::SwapReg: return false;
        case EIR_Node::RegLeaLocal: return false;
        case EIR_Node::RegLeaArg: return false;

        case EIR_Node::CMP: {
            if (ir_node.cmp_operands[0].typ == EIROperand::GLOBAL || ir_node.cmp_operands[0].typ == EIROperand::GLOBAL_DEREF) return true;
            if (ir_node.cmp_operands[1].typ == EIROperand::GLOBAL || ir_node.cmp_operands[1].typ == EIROperand::GLOBAL_DEREF) return true;
            return false;
        }
        case EIR_Node::MoveGeneric: {
            if (ir_node.move_generic.op_to.typ == EIROperand::GLOBAL || ir_node.move_generic.op_to.typ == EIROperand::GLOBAL_DEREF) return true;
            if (ir_node.move_generic.op_from.typ == EIROperand::GLOBAL || ir_node.move_generic.op_from.typ == EIROperand::GLOBAL_DEREF) return true;
            return false;
        }

        // Floats
        case EIR_Node::IR_CAST: return false;
        case EIR_Node::IR_FCAST: return false;
        case EIR_Node::_LOAD_FLOAT: return false;
        case EIR_Node::_FLOAT_TO_REG: return false;
        case EIR_Node::FSetEAX: return false;
        case EIR_Node::IR_FSGN: return false;

        default: {
            std::print("UNKNOWN TYP {} @{:08X} in IR_Node_uses_symbols\n", (int)ir_node.typ, ir_node.offset);
            std::fflush(stdout);
            assert(false);
            return false;
        }; break;
    }
}

bool
IR_Node_reads_reg(const IR_Node& ir_node, EIRReg reg)
{
    switch (ir_node.typ)
    {
        // TODO(mrsteyk): proper checks...
        case EIR_Node::Enter: return true;
        case EIR_Node::Leave: return true;
        case EIR_Node::FIX_ESP: return false;

        // TODO(mrsteyk): proper checks...
        case EIR_Node::IR_JUMPGE: return ir_node.jumpge.r1 == reg || ir_node.jumpge.r2 == reg;
        case EIR_Node::Call: return false;
        case EIR_Node::CallEAX: return reg == EIRReg::EAX;
        case EIR_Node::Jump: return false;
        case EIR_Node::JumpC: return ir_node.jumpc.reg == reg;
        case EIR_Node::JCC: return false;

        case EIR_Node::SetEAX: return false;

        case EIR_Node::PushReg: return ir_node.push_pop_reg.reg == reg;
        case EIR_Node::PopReg: return false;

        case EIR_Node::SwapReg: return ir_node.swap_reg.r1 == reg || ir_node.swap_reg.r2 == reg;
        case EIR_Node::RegLeaLocal: return false;
        case EIR_Node::RegLeaArg: return false;

        case EIR_Node::CMP: {
            if ((ir_node.cmp_operands[0].typ == EIROperand::REGISTER || ir_node.cmp_operands[0].typ == EIROperand::REGISTER_PTR) && ir_node.cmp_operands[0].reg == reg) return true;
            if ((ir_node.cmp_operands[1].typ == EIROperand::REGISTER || ir_node.cmp_operands[1].typ == EIROperand::REGISTER_PTR) && ir_node.cmp_operands[1].reg == reg) return true;
            return false;
        }
        case EIR_Node::MoveGeneric: {
            if ((ir_node.move_generic.op_from.typ == EIROperand::REGISTER || ir_node.move_generic.op_from.typ == EIROperand::REGISTER_PTR) && ir_node.move_generic.op_from.reg == reg) return true;
            return false;
        }

        // Floats
        // TODO(mrsteyk): proper checks...
        case EIR_Node::IR_CAST: return ir_node.reg == reg;
        case EIR_Node::IR_FCAST: return ir_node.reg == reg;
        case EIR_Node::_LOAD_FLOAT: return ir_node.reg == reg;
        case EIR_Node::_FLOAT_TO_REG: return ir_node.reg == reg;
        case EIR_Node::FSetEAX: return false;
        case EIR_Node::IR_FSGN: return false;

        default: {
            std::print("UNKNOWN TYP {} @{:08X} in IR_Node_reads_reg\n", (int)ir_node.typ, ir_node.offset);
            std::fflush(stdout);
            assert(false);
            return false;
        }; break;
    }
}

// bool
// IR_Node_alters_cf(const IR_Node& ir_node)
// {
//     switch (ir_node.typ)
//     {
//         using enum EIR_Node;

//         case Call: return true;
//         case CallEAX: return true;
//         case JCC: return true;
//         case JCC: return true;

//         default: return false;
//     }
// }

bool
IR_Node_writes_reg(const IR_Node& ir_node, EIRReg reg)
{
    switch (ir_node.typ)
    {
        // TODO(mrsteyk): proper checks...
        case EIR_Node::Enter: return true;
        case EIR_Node::Leave: return true;
        case EIR_Node::FIX_ESP: return false;

        // TODO(mrsteyk): proper checks...
        case EIR_Node::IR_JUMPGE: return false;
        case EIR_Node::Call: return reg == EIRReg::EAX || reg == EIRReg::ECX || reg == EIRReg::EDX;
        case EIR_Node::CallEAX: return reg == EIRReg::EAX || reg == EIRReg::ECX || reg == EIRReg::EDX;
        case EIR_Node::Jump: return true;
        case EIR_Node::JumpC: return true;
        case EIR_Node::JCC: return true;

        case EIR_Node::SetEAX: return reg == EIRReg::EAX;

        case EIR_Node::PushReg: return false;
        case EIR_Node::PopReg: return ir_node.push_pop_reg.reg == reg;

        case EIR_Node::SwapReg: return ir_node.swap_reg.r1 == reg || ir_node.swap_reg.r2 == reg;
        case EIR_Node::RegLeaLocal: return ir_node.reg_stack.reg == reg;
        case EIR_Node::RegLeaArg: return ir_node.reg_stack.reg == reg;

        case EIR_Node::CMP: return false;
        case EIR_Node::MoveGeneric: {
            if (ir_node.move_generic.op_to.typ == EIROperand::REGISTER && ir_node.move_generic.op_to.reg == reg) return true;
            return false;
        }

        // Floats
        // TODO(mrsteyk): proper checks...
        case EIR_Node::IR_CAST: return ir_node.reg == reg;
        case EIR_Node::IR_FCAST: return ir_node.reg == reg;
        case EIR_Node::_LOAD_FLOAT: return ir_node.reg == reg;
        case EIR_Node::_FLOAT_TO_REG: return ir_node.reg == reg;
        case EIR_Node::FSetEAX: return reg == EIRReg::EAX;
        case EIR_Node::IR_FSGN: return reg == EIRReg::EAX;
        // case EIR_Node::IR_FSGN: return false;

        default: {
            std::print("UNKNOWN TYP {} @{:08X} in IR_Node_writes_reg\n", (int)ir_node.typ, ir_node.offset);
            std::fflush(stdout);
            assert(false);
            return false;
        }; break;
    }
}

static inline std::string
IROperand_to_string(const IROperand& op)
{
    switch(op.typ)
    {
        using enum EIROperand;
        case INVALID: {
            // assert(false);
            return "INVALID";
        }
        default: {
            assert(false);
            return "INVALID_ENUM_VALUE";
        }

        case REGISTER: return std::string(EIRReg_to_string(op.reg));
        case REGISTER_PTR: return std::format("[{}]", EIRReg_to_string(op.reg));

        case ARG: return std::format("ARG({})", op.stack_off);
        case LOCAL: return std::format("LOCAL({})", op.stack_off);

        case GLOBAL: return std::string(op.symbol_name);
        case GLOBAL_DEREF: return std::format("[{}]", op.symbol_name);

        case CONSTANT: return std::format("{:08X}", op.constant);
    }
}

static inline std::string
IR_Node_to_string(const IR_Node& ir_node)
{
    switch (ir_node.typ)
    {
        case EIR_Node::Enter: return std::format("ENTER({})", ir_node.max_frame);
        case EIR_Node::Leave: return std::format("LEAVE({})", ir_node.pop_sz);
        case EIR_Node::FIX_ESP: return std::format("FIX_ESP({})", ir_node.fix_esp);

        case EIR_Node::IR_JUMPGE: return std::format("JumpGE({}, {})", EIRReg_to_string(ir_node.jumpge.r1), EIRReg_to_string(ir_node.jumpge.r2));
        case EIR_Node::Call: return std::format("Call({}, {})", ir_node.call.symbol_name, ir_node.call.foreign);
        case EIR_Node::CallEAX: return "CallEAX";
        case EIR_Node::Jump: return std::format("Jump({})", ir_node.symbol_name);
        case EIR_Node::JumpC: return std::format("JumpC({}, {})", ir_node.jumpc.t, ir_node.jumpc.symbol_name);
        case EIR_Node::JCC: return std::format("JCC({}, {})", EIR_Cond_to_string(ir_node.jcc.cond), ir_node.jcc.symbol_name);

        case EIR_Node::SetEAX: return std::format("SetEAX({})", EIR_Cond_to_string(ir_node.set_eax.cond));

        case EIR_Node::PushReg: return std::format("PushReg({}, {})", EIRReg_to_string(ir_node.push_pop_reg.reg), ir_node.push_pop_reg.off);
        case EIR_Node::PopReg: return std::format("PopReg({}, {})", EIRReg_to_string(ir_node.push_pop_reg.reg), ir_node.push_pop_reg.off);

        case EIR_Node::SwapReg: return std::format("SwapReg({}, {})", EIRReg_to_string(ir_node.swap_reg.r1), EIRReg_to_string(ir_node.swap_reg.r2));
        case EIR_Node::RegLeaLocal: return std::format("RegLeaLocal({}, {})", EIRReg_to_string(ir_node.reg_stack.reg), ir_node.reg_stack.disp);
        case EIR_Node::RegLeaArg: return std::format("RegLeaArg({}, {})", EIRReg_to_string(ir_node.reg_stack.reg), ir_node.reg_stack.disp);

        case EIR_Node::CMP: return std::format("CMP({}, {})", IROperand_to_string(ir_node.cmp_operands[0]), IROperand_to_string(ir_node.cmp_operands[1]));
        case EIR_Node::MoveGeneric: return std::format("MoveGeneric({}, {})", IROperand_to_string(ir_node.move_generic.op_to), IROperand_to_string(ir_node.move_generic.op_from));

        case EIR_Node::IR_CAST: return std::format("IR_CAST({})", EIRReg_to_string(ir_node.reg));
        case EIR_Node::IR_FCAST: return std::format("IR_FCAST({})", EIRReg_to_string(ir_node.reg));
        case EIR_Node::_LOAD_FLOAT: return std::format("_LOAD_FLOAT({})", EIRReg_to_string(ir_node.reg));
        case EIR_Node::_FLOAT_TO_REG: return std::format("_FLOAT_TO_REG({})", EIRReg_to_string(ir_node.reg));
        case EIR_Node::FSetEAX: return std::format("FSetEAX({})", EIR_Cond_to_string(ir_node.set_eax.cond));
        case EIR_Node::IR_FSGN: return "IR_FSGN";

        default: {
            assert(false);
            return std::format("UNKNOWN TYP {} @{:08X}", (int)ir_node.typ, ir_node.offset);
        }; break;
    }
}

void
Symbol_encode(std::vector<uint8_t>& out, std::string_view symbol_name, const std::vector<Symbol>& local_syms, const std::vector<std::string_view>& foreign_syms)
{
    uint32_t foreign = 0;
    ptrdiff_t idx;

    auto ls = local_syms.begin();
    for (; ls != local_syms.end(); ++ls)
    {
        if (ls->name == symbol_name)
        {
            break;
        }
    }
    if (ls != local_syms.end())
    {
        idx = ls - local_syms.begin();
    }
    else
    {
        foreign = 1;
        auto ls = foreign_syms.begin();
        for (; ls != foreign_syms.end(); ++ls)
        {
            if (*ls == symbol_name)
            {
                break;
            }
        }
        assert(ls != foreign_syms.end());
        idx = ls - foreign_syms.begin();
    }
    assert(idx < 0xFFFFFF);

    auto cur = out.size();
    out.resize(cur + 4);
    *(uint32_t*)(out.data() + cur) = ((uint32_t)idx) | (foreign << 31);
}

// TODO(mrsteyk): foreign symbols...
void
IROperand_encode(std::vector<uint8_t>& out, const IROperand& op, const std::vector<Symbol>& local_syms, const std::vector<std::string_view>& foreign_syms)
{
    out.push_back((uint8_t)op.typ);
    auto cur = out.size();
    switch (op.typ)
    {
        using enum EIROperand;

        case INVALID: { assert(false); return; }

        case ARG:
        case LOCAL: {
            out.resize(cur + 4);
            *(int32_t*)(out.data() + cur) = op.stack_off;
            return;
        }

        case CONSTANT: {
            out.resize(cur + 4);
            *(uint32_t*)(out.data() + cur) = op.constant;
            return;
        }

        case REGISTER:
        case REGISTER_PTR: {
            out.push_back((uint8_t)op.reg);
            return;
        }

        case GLOBAL:
        case GLOBAL_DEREF: {
            Symbol_encode(out, op.symbol_name, local_syms, foreign_syms);
            return;
        }
    }
}

// TODO(mrsteyk): foreign symbols...
void
IRNode_encode(std::vector<uint8_t>& out, const IR_Node& ir_node, const std::vector<Symbol>& local_syms, const std::vector<std::string_view>& foreign_syms)
{
    out.push_back((uint8_t)ir_node.typ);
    // assert(ir_node.sym_def_len < 0xFFFFFF);
    // {
    //     auto cur = out.size();
    //     out.resize(cur + 4);
    //     *(uint32_t*)(out.data() + cur) = ir_node.sym_def_len;
    // }
    // if (ir_node.sym_def_len)
    // {
    //     assert(ir_node.sym_def_start < 0xFFFFFF);
    //     auto cur = out.size();
    //     out.resize(cur + 4);
    //     *(uint32_t*)(out.data() + cur) = ir_node.sym_def_start;
    // }

    auto cur = out.size();
    switch (ir_node.typ)
    {
        using enum EIR_Node;

        case Enter: {
            out.resize(cur + 4);
            *(int32_t*)(out.data() + cur) = ir_node.max_frame;
            return;
        }
        case Leave: {
            out.resize(cur + 2);
            *(uint16_t*)(out.data() + cur) = (uint16_t)ir_node.pop_sz;
            return;
        }
        case FIX_ESP: {
            out.resize(cur + 4);
            *(int32_t*)(out.data() + cur) = ir_node.fix_esp;
            return;
        }

        case SetEAX:
        case FSetEAX: {
            out.push_back((uint8_t)ir_node.set_eax.cond);
            return;
        }

        case Call: {
            // Foreign info is useless?
            Symbol_encode(out, ir_node.call.symbol_name, local_syms, foreign_syms);
            return;
        }
        case Jump: {
            Symbol_encode(out, ir_node.symbol_name, local_syms, foreign_syms);
            return;
        }

        case JumpC: {
            out.resize(cur + 2);
            *(uint8_t*)(out.data() + cur + 0) = (uint8_t)ir_node.jumpc.reg;
            *(uint8_t*)(out.data() + cur + 1) = ir_node.jumpc.t ? 1 : 0;
            Symbol_encode(out, ir_node.jumpc.symbol_name, local_syms, foreign_syms);
            return;
        }

        case JCC: {
            out.reserve(cur + 4 + 1);
            out.push_back((uint8_t)ir_node.jcc.cond);
            Symbol_encode(out, ir_node.jcc.symbol_name, local_syms, foreign_syms);
            return;
        }

        case PushReg:
        case PopReg: {
            out.resize(cur + 1 + 4);
            *(uint8_t*)(out.data() + cur + 0) = (uint8_t)ir_node.push_pop_reg.reg;
            *(int32_t*)(out.data() + cur + 1) = (int32_t)ir_node.push_pop_reg.off;
            return;
        }

        case SwapReg: {
            out.resize(cur + 2);
            *(uint8_t*)(out.data() + cur + 0) = (uint8_t)ir_node.swap_reg.r1;
            *(uint8_t*)(out.data() + cur + 1) = (uint8_t)ir_node.swap_reg.r2;
            return;
        }

        case RegLeaLocal:
        case RegLeaArg: {
            out.resize(cur + 1 + 4);
            *(uint8_t*)(out.data() + cur + 0) = (uint8_t)ir_node.reg_stack.reg;
            *(int32_t*)(out.data() + cur + 1) = (int32_t)ir_node.reg_stack.disp;
            return;
        }

        case IR_JUMPGE: {
            out.resize(cur + 2);
            *(uint8_t*)(out.data() + cur + 0) = (uint8_t)ir_node.jumpge.r1;
            *(uint8_t*)(out.data() + cur + 1) = (uint8_t)ir_node.jumpge.r2;
            return;
        }

        case IR_CAST:
        case IR_FCAST:
        case _LOAD_FLOAT:
        case _FLOAT_TO_REG: {
            out.push_back((uint8_t)ir_node.reg);
            return;
        }

        // Self sufficient
        case CallEAX: return;
        case IR_FSGN: return;

        // Fucking bullshit
        case CMP: {
            IROperand_encode(out, ir_node.cmp_operands[0], local_syms, foreign_syms);
            IROperand_encode(out, ir_node.cmp_operands[1], local_syms, foreign_syms);
            return;
        }
        // Fucking bullshit
        case MoveGeneric: {
            IROperand_encode(out, ir_node.move_generic.op_to, local_syms, foreign_syms);
            IROperand_encode(out, ir_node.move_generic.op_from, local_syms, foreign_syms);
            return;
        }
    }
    assert(false);
}

void
decompiler(std::span<const uint8_t> code_orig, std::span<const Symbol> syms_unsorted, std::span<const Relocation> rel_relocs, std::span<const Relocation> abs_relocs)
{
    auto known_sym_table = get_table();

    std::vector<uint8_t> code;
    code.resize(code_orig.size());
    memcpy(code.data(), code_orig.data(), code_orig.size());

    std::vector<Symbol> syms_(syms_unsorted.begin(), syms_unsorted.end());
    std::sort(syms_.begin(), syms_.end(), [](const Symbol& a, const Symbol& b) -> int
        {
            return a.rva < b.rva;
        });

    std::unordered_map<std::string_view, Symbol> syms;
    for (const auto& s : syms_)
    {
        syms[s.name] = s;
    }

    std::vector<TypedRelocation> relocs;

    // First let's process relative
    for(const auto& r : rel_relocs)
    {
        TypedRelocation reloc;
        reloc.r = r;
        reloc.foreign = !syms.contains(r.symbol_name);
        reloc.relative = true;
        relocs.emplace_back(std::move(reloc));
    }
    // Absolute
    for(const auto& r : abs_relocs)
    {
        TypedRelocation reloc;
        reloc.r = r;
        reloc.foreign = !syms.contains(r.symbol_name);
        reloc.relative = false;
        relocs.emplace_back(std::move(reloc));
    }

    std::sort(relocs.begin(), relocs.end(), [](const TypedRelocation& a, const TypedRelocation& b) -> int
        {
            return a.r.rva < b.r.rva;
        });

    syms.clear();
    // Rewrite every symbol we know.
    #define REWRITE 1
    std::vector<std::string> renamed_container;
    renamed_container.reserve(known_sym_table.size());
    for (auto& s : syms_)
    {
        #if REWRITE
        if (s.name.length() <= 13 && s.name[0] == '_' && evil_hash_str_valid(s.name.substr(2)))
        {
            auto tc = s.name[1];
            // array? || type || function || variable
            if (tc == 'a' || tc == 't' || tc == 'f' || tc == 'v')
            {
                const auto en = s.name.substr(2);
                // Try to find against known values...
                uint32_t eh = evil_hash_str_back(en);
                auto ks = known_sym_table.find(eh);
                if (ks != known_sym_table.end())
                {
                    auto old_name = s.name;
                    renamed_container.push_back(std::format("_{}{}", tc, ks->second));
                    std::string_view last = std::string_view(renamed_container[renamed_container.size() - 1]);
                    s.name = last;
                    std::print("Evil match for `{}` - `{}`\n", old_name, s.name);

                    for (auto& reloc : relocs)
                    {
                        if (reloc.r.symbol_name == old_name)
                        {
                            reloc.r.symbol_name = s.name;
                        }
                    }
                }
            }
        }
        #endif

        syms[s.name] = s;
    }

    // Print all symbols again just in case
    // std::print("Local symbols:\n");
    // for (const auto& s : syms_)
    // {
    //     std::print(" - `{}`\n", s.name);
    // }

    // Debug print all FOREIGN relcos
    #if 1
    size_t foreign_relocs_num = 0;
    for (const auto& r : relocs)
    {
        if (!r.foreign) continue;
        foreign_relocs_num++;
    }
    std::print("Foreign relocs: {}\n", foreign_relocs_num);
    // for (const auto& r : foreign_relocs)
    // {
    //     std::print(" - {} @{:08X} {}\n", r.r.symbol_name, r.r.rva, r.relative ? "FOREIGN_REL" : "FOREIGN_ABS");
    // }
    {
        std::unordered_set<std::string_view> foreign_symbols;
        for (const auto& r : relocs)
        {
            if (!r.foreign) continue;

            foreign_symbols.insert(r.r.symbol_name);
        }
        std::print("Foreign symbols: {}\n", foreign_symbols.size());
        for (const auto& s : foreign_symbols)
        {
            // std::print(" - {}\n", s);
            std::print(" - {}", s);
            if (s.length() <= 13 && s[0] == '_' && evil_hash_str_valid(s.substr(2)))
            {
                auto tc = s[1];
                // array? || type || function || variable
                if (tc == 'a' || tc == 't' || tc == 'f' || tc == 'v')
                {
                    const auto en = s.substr(2);
                    // Try to find against known values...
                    uint32_t eh = evil_hash_str_back(en);
                    auto ks = known_sym_table.find(eh);
                    if (ks != known_sym_table.end())
                    {
                        std::print(" | evil match: {}", ks->second);
                        #if REWRITE
                        // fucking hell man
                        // TODO(mrsteyk): move to non ifdef'd block.
                        renamed_container.push_back(std::format("_{}{}", tc, ks->second));
                        std::string_view last = std::string_view(renamed_container[renamed_container.size() - 1]);
                        for (auto ri = relocs.begin(); ri != relocs.end(); ++ri)
                        {
                            if (ri->r.symbol_name == s)
                            {
                                // ri->r.symbol_name = ks->second;
                                ri->r.symbol_name = last;
                            }
                        }
                        #endif
                    }
                    else {
                        std::print(" | {}", eh);
                    }
                }
            }
            // std::print(" | len {}", s.length());
            std::print("\n");
        }
    }
    #endif

    // Print all relocs again just in case
    // std::print("Relocs:\n");
    // for (const auto& r : relocs)
    // {
    //     std::print(" - `{}`\n", r.r.symbol_name);
    // }

    // Let's talk about the general flow of the Blitz3D binary blob.
    //
    // First we have main function:
    //  - Enter with however many fucking locals it needs
    //  - calls __bbRestore(__DATA)
    //  - calls __bbLoadLibs(__LIBS)
    //  - jsr main_begin
    //  - jump main_leave
    //
    // Next we have main_begin:
    //  - createVars(sem_env) then code() them if not null
    //  - debug enter
    //  - translate statements
    //  - emit return
    //
    // Then main_leave:
    //  - deleteVars(sem_env)
    //  - debug leave
    //  - leave
    //
    // Then structs get translated
    // Then functions get translated

    // Make the instruction stream.
    std::vector<DisassembledInstruction> ins;
    uint32_t code_end = 0;
    {
        // Init Zydis for x86
        ZydisDecoder zd;
        if (!ZYAN_SUCCESS(ZydisDecoderInit(&zd, ZYDIS_MACHINE_MODE_LEGACY_32, ZYDIS_STACK_WIDTH_32)))
        {
            std::print("Epic Zydis fail init!\n");
            return;
        }

        // Disassemble whole stream.
        DisassembledInstruction di{};
        di.offset = 0;
        while(di.offset < code.size())
        {
            if (code[di.offset] == 0)
            {
                std::print("Code ends @{:08X}? {} bytes ({} KB, {} MB)\n", di.offset, di.offset, di.offset>>10, di.offset>>20);
                code_end = di.offset;
                break;
            }

            if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&zd, code.data() + di.offset, code.size() - di.offset, &di.instruction, di.operands)))
            {
                std::print("Code ended abruptly @{:08X}? Zydis fail!\n", di.offset);
                code_end = di.offset;
                break;
            }

            ins.emplace_back(di);
            di.offset += di.instruction.length;
        }
    }

    {
        auto ins_size = ins.size();
        auto ins_size_bytes = ins_size * sizeof(ins[0]);
        std::print("Ins size {} elements, {} bytes ({} KB, {} MB)\n", ins_size, ins_size_bytes, ins_size_bytes>>10, ins_size_bytes>>20);
    }

    // for (const auto& r : relocs)
    // {
    //     if (r.r.rva >= code_end)
    //     {
    //         std::print("Symbol relocation {} {} has RVA {:08X} past code end {:08X}!!!\n", r.r.symbol_name, r.relative, r.r.rva, code_end);
    //         std::fflush(stdout);
    //         assert(false);
    //     }
    // }

    // Formatter shit
    ZydisFormatter zf;
    char zf_text[96];
    if (!ZYAN_SUCCESS(ZydisFormatterInit(&zf, ZYDIS_FORMATTER_STYLE_INTEL_MASM)))
    {
        std::print("Epic Zydis fail init formatter!\n");
        return;
    }

    std::vector<IR_Node> irns;
    irns.reserve(ins.size());

    std::vector<uint32_t> sym_def_runs;
    sym_def_runs.reserve(syms_.size());

    bool has_reloc = false;
    size_t last_i = 0;
    size_t last_irns_size = 0;
    bool last_was_unhandled = true;
    bool ignore_size_check = true;
    auto r_last = relocs.begin();
#define PRINT_IN_INS 1
    for (size_t i = 0; i < ins.size(); i++)
    {
#if 1
        if ((i - last_i) > 1)
        {
            // We skipped too much unwillingly, let's check if we ever had a relocation
            [[maybe_unused]] auto delta = i - last_i;
            auto offset_start = ins[last_i].offset;
            auto offset_end = ins[i].offset;

            auto r = r_last;
            for (; r != relocs.end(); ++r)
            {
                if (r->r.rva >= offset_start && r->r.rva < offset_end)
                {
                    // Wait how will I ever check that I passed it correctly?
#if PRINT_IN_INS
                    std::print("PREVIOUS INSTRUCTIONS HAD RELOCS!!! {}\n", delta);
                    std::fflush(stdout);
#endif
                    assert(false && "PREVIOUS INSTRUCTIONS HAD RELOCS");
                    break;
                }

                if (r->r.rva >= offset_end)
                {
                    break;
                }
            }
        }
#endif
        last_i = i;
#if 1
        if (!last_was_unhandled && !ignore_size_check)
        {
            if (last_irns_size == irns.size())
            {
#if PRINT_IN_INS
                std::print("FORGOR IRNS INSERT!!!\n");
                std::fflush(stdout);
#endif
                // assert(false && "FORGOR IRNS INSERT");
            }
        }
#endif
#if 0
        if (last_was_unhandled)
        {
            // SCREAM REEEEEE
            assert(false && "last_was_unhandled");
        }
#endif
        last_irns_size = irns.size();
        last_was_unhandled = false;
        ignore_size_check = false;

        const auto& i1 = ins[i];
        if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_NOP)
        {
            ignore_size_check = true;
            continue;
        }
        auto offset = i1.offset;

        IR_Node ir_node{};
        ir_node.offset = offset;

        std::vector<TypedRelocation>::iterator r;
        // Find relocation for current instruction
        {
            if (has_reloc)
            {
#if PRINT_IN_INS
                std::print("PREV INS HAS RELOC @{:08X}\n", ins[i - 1].offset);
                std::fflush(stdout);
#endif
            }
            assert(!has_reloc);
            has_reloc = false;

            r = r_last;
            auto offset_end = offset + i1.instruction.length;
            for (; r != relocs.end(); ++r)
            {
                if (r->r.rva >= offset && r->r.rva < offset_end)
                {
                    has_reloc = true;
                    break;
                }

                if (r->r.rva >= offset_end)
                {
                    break;
                }
            }
            r_last = r;
        }

        {
            size_t sym_def_start = sym_def_runs.size();
            size_t sym_def_len = 0;
            // idfk why I want this tbh
            for (size_t sym_index = 0; sym_index < syms_.size(); ++sym_index)
            {
                const auto& s = syms_[sym_index];
                if (s.rva == offset)
                {
#if PRINT_IN_INS
                    std::print("\t{}: // LABEL\n", s.name);
#endif
                    sym_def_runs.push_back((uint32_t)sym_index);
                    sym_def_len++;
                }
            }

            if (sym_def_len)
            {
                ir_node.sym_def_len = sym_def_len;
                ir_node.sym_def_start = sym_def_start;
            }
        }

        // Match enter
        if (i < ins.size() - 5 && ins[i].offset % 16 == 0)
        {
            // const auto& i2 = ins[i + 1];
            // const auto& i3 = ins[i + 2];
            // const auto& i4 = ins[i + 3];
            // const auto& i5 = ins[i + 4];

            const auto& i6 = ins[i + 5];

            // It is faster to compare bytes...
            auto offset = i1.offset;
            if (code[offset + 0] == 0x53 && code[offset + 1] == 0x56 && code[offset + 2] == 0x57 && code[offset + 3] == 0x55
                && code[offset + 4] == 0x89 && code[offset + 5] == 0xE5
            )
            {
                auto max_frame = 0;
                if (i6.instruction.mnemonic == ZYDIS_MNEMONIC_SUB
                    && i6.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i6.operands[0].reg.value == ZYDIS_REGISTER_ESP
                    && i6.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE
                )
                {
                    // Maybe correct?
                    // Sometimes there can be fix esp right after enter.
                    max_frame = i6.operands[1].imm.value.s;
                }
#if PRINT_IN_INS
                std::print("\n__ENTER {} @{:08X}\n", max_frame, offset);
#endif

                i += 5 - 1;
                if (max_frame) i++;
                assert(!has_reloc);
                last_i = i;

                ir_node.typ = EIR_Node::Enter;
                ir_node.max_frame = max_frame;
                irns.emplace_back(std::move(ir_node));

                continue;
            }
        }

        // Match leave
        if (i < ins.size() - 5)
        {
            // const auto& i2 = ins[i + 1];
            // const auto& i3 = ins[i + 2];
            // const auto& i4 = ins[i + 3];
            // const auto& i5 = ins[i + 4];

            const auto& i6 = ins[i + 5];

            // It is faster to compare bytes...
            auto offset = i1.offset;
            if (code[offset + 0] == 0x89 && code[offset + 1] == 0xEC
                && code[offset + 2] == 0x5D && code[offset + 3] == 0x5F && code[offset + 4] == 0x5E && code[offset + 5] == 0x5B
                && code[offset + 6] == 0xC2
            )
            {
                auto pop_sz = i6.operands[0].imm.value.s;
#if PRINT_IN_INS
                std::print("_LEAVE {} @{:08X}\n\n", pop_sz, offset);
#endif

                i += 6 - 1;
                assert(!has_reloc);
                last_i = i;

                ir_node.typ = EIR_Node::Leave;
                ir_node.pop_sz = pop_sz;
                irns.emplace_back(std::move(ir_node));

                continue;
            }
        }

        // Try to match float shit
        if (i < ins.size() - 2)
        {
            const auto& i2 = ins[i + 1];
            const auto& i3 = ins[i + 2];

            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_PUSH && i3.instruction.mnemonic == ZYDIS_MNEMONIC_POP
                && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i3.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER
                && i1.operands[0].reg.value == i3.operands[0].reg.value
            )
            {
                // %l
                auto reg = i1.operands[0].reg.value;
                auto reg_ir = zydis_reg_to_ir(reg);
#if PRINT_IN_INS
                auto reg_str = std::string_view(ZydisRegisterGetString(reg));
#endif

                // Now check what the fuck do we have in between.
                if (i2.instruction.mnemonic == ZYDIS_MNEMONIC_FISTP)
                {
                    // Convert ST(0) to integer.
#if PRINT_IN_INS
                    std::print("IR_CAST {} @{:08X}\n", reg_str, offset);
#endif
                    i += 3 - 1;
                    assert(!has_reloc);
                    last_i = i;

                    ir_node.typ = EIR_Node::IR_CAST;
                    ir_node.reg = reg_ir;
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }
                else if (i2.instruction.mnemonic == ZYDIS_MNEMONIC_FLD)
                {
                    // Load ST(0).
                    // This is in default clause in munchFP so idk the name...
#if PRINT_IN_INS
                    std::print("_LOAD_FLOAT {} @{:08X}\n", reg_str, offset);
#endif
                    i += 3 - 1;
                    assert(!has_reloc);
                    last_i = i;

                    ir_node.typ = EIR_Node::_LOAD_FLOAT;
                    ir_node.reg = reg_ir;
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }
                else if (i2.instruction.mnemonic == ZYDIS_MNEMONIC_FSTP)
                {
                    // Copy ST(0).
                    // This is in default clause so idk the name...
#if PRINT_IN_INS
                    std::print("_FLOAT_TO_REG {} @{:08X}\n", reg_str, offset);
#endif
                    i += 3 - 1;
                    assert(!has_reloc);
                    last_i = i;

                    ir_node.typ = EIR_Node::_FLOAT_TO_REG;
                    ir_node.reg = reg_ir;
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }
                else if (i2.instruction.mnemonic == ZYDIS_MNEMONIC_FILD)
                {
                    // Load ST(0) from integer.
#if PRINT_IN_INS
                    std::print("IR_FCAST {} @{:08X}\n", reg_str, offset);
#endif
                    i += 3 - 1;
                    assert(!has_reloc);
                    last_i = i;

                    ir_node.typ = EIR_Node::IR_FCAST;
                    ir_node.reg = reg_ir;
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }
                else {
                    // TODO(mrsteyk): assert
#if PRINT_IN_INS
                    std::print("PUSH_UNK_POP {} @{:08X} - {}\n", reg_str, i1.offset, ZydisMnemonicGetString(i2.instruction.mnemonic));
#endif
                    i += 3 - 1;
                    assert(!has_reloc);
                    last_i = i;
                    continue;
                }
            }
        }

        // Try to match:
        //  - IR_JUMPT
        //  - IR_JUMPF
        //  - IR_JUMPGE
        if (i < ins.size() - 1)
        {
            const auto& i2 = ins[i + 1];

            // IR_JUMPT/IR_JUMPF in munchReg
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_AND
                && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER
                && i1.operands[0].reg.value == i1.operands[1].reg.value
            )
            {
                if (i2.instruction.mnemonic == ZYDIS_MNEMONIC_JNZ && i2.operands[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                {
                    assert(!has_reloc);
                    has_reloc = false;
                    r = relocs.begin();
                    for (; r != relocs.end(); ++r)
                    {
                        if (r->r.rva >= i2.offset && r->r.rva < (i2.offset + i2.instruction.length))
                        {
                            has_reloc = true;
                            break;
                        }
                    }

                    assert(has_reloc && !r->foreign);

#if PRINT_IN_INS
                    std::print("IR_JUMPT {} @{:08X}\n", r->r.symbol_name, i1.offset);
#endif
                    i += 2 - 1;
                    last_i = i;
                    has_reloc = false;

                    ir_node.typ = EIR_Node::JumpC;
                    ir_node.jumpc.reg = zydis_reg_to_ir(i1.operands[0].reg.value);
                    ir_node.jumpc.t = true;
                    ir_node.jumpc.symbol_name = r->r.symbol_name;
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }
                else if (i2.instruction.mnemonic == ZYDIS_MNEMONIC_JZ && i2.operands[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                {
                    assert(!has_reloc);
                    has_reloc = false;
                    r = relocs.begin();
                    for (; r != relocs.end(); ++r)
                    {
                        if (r->r.rva >= i2.offset && r->r.rva < (i2.offset + i2.instruction.length))
                        {
                            has_reloc = true;
                            break;
                        }
                    }

#if PRINT_IN_INS
                    std::print("IR_JUMPF {} @{:08X}\n", r->r.symbol_name, i1.offset);
#endif
                    i += 2 - 1;
                    last_i = i;
                    has_reloc = false;

                    assert(!r->foreign);
                    ir_node.typ = EIR_Node::JumpC;
                    ir_node.jumpc.t = false;
                    ir_node.jumpc.symbol_name = r->r.symbol_name;
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }
            }

            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_CMP
                && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER
                && i2.instruction.mnemonic == ZYDIS_MNEMONIC_JNB
            )
            {
                r = relocs.begin();
                for (; r != relocs.end(); ++r)
                {
                    if (r->r.rva >= i2.offset && r->r.rva < (i2.offset + i2.instruction.length))
                    {
                        has_reloc = true;
                        break;
                    }
                }

                auto rl = i1.operands[0].reg.value;
                auto rr = i1.operands[1].reg.value;

#if PRINT_IN_INS
                std::print("IR_JUMPGE {} {} -> {} @{:08X}\n", ZydisRegisterGetString(rl), ZydisRegisterGetString(rr), r->r.symbol_name, i1.offset);
#endif
                i += 2 - 1;
                last_i = i;
                has_reloc = false;

                assert(r->r.symbol_name == "__bbArrayBoundsEx");
                ir_node.typ = EIR_Node::IR_JUMPGE;
                ir_node.jumpge.r1 = zydis_reg_to_ir(rl);
                ir_node.jumpge.r2 = zydis_reg_to_ir(rr);
                irns.emplace_back(std::move(ir_node));

                continue;
            }
        }

        // Try to match Relops broken up... (I separate _CMP from the actual _SET_EAX because internally it can move registers around)
        // But IR_SETCC = _CMP + _SET_EAX
        if (i < ins.size() - 1)
        {
            const auto& i2 = ins[i + 1];

            if (is_setc(i1.instruction.mnemonic) && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[0].reg.value == ZYDIS_REGISTER_AL
                && i2.instruction.mnemonic == ZYDIS_MNEMONIC_MOVZX && i2.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i2.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER
                && i2.operands[0].reg.value == ZYDIS_REGISTER_EAX && i2.operands[1].reg.value == ZYDIS_REGISTER_AL
            )
            {
                // Blitz3D calls those relops
                // I call those _SET_EAX
                std::string_view func = "_SET_EAX UNK";
                ir_node.typ = EIR_Node::SetEAX;
                switch(i1.instruction.mnemonic)
                {
                    case ZYDIS_MNEMONIC_SETZ:   func = "_SET_EAX EQ"; ir_node.set_eax.cond = EIR_Cond::EQ; break;
                    case ZYDIS_MNEMONIC_SETNZ:  func = "_SET_EAX NE"; ir_node.set_eax.cond = EIR_Cond::NE; break;
                    case ZYDIS_MNEMONIC_SETL:   func = "_SET_EAX LT"; ir_node.set_eax.cond = EIR_Cond::LT; break;
                    case ZYDIS_MNEMONIC_SETNLE: func = "_SET_EAX GT"; ir_node.set_eax.cond = EIR_Cond::GT; break;
                    case ZYDIS_MNEMONIC_SETLE:  func = "_SET_EAX LE"; ir_node.set_eax.cond = EIR_Cond::LE; break;
                    case ZYDIS_MNEMONIC_SETNL:  func = "_SET_EAX GE"; ir_node.set_eax.cond = EIR_Cond::GE; break;
                    default: std::print("_SET_EAX UNK @{:08X} Unhandled\n", offset); assert(false); break;
                }
#if PRINT_IN_INS
                std::print("{} @{:08X}\n", func, offset);
#endif
                i += 2 - 1;
                assert(!has_reloc);
                last_i = i;

                irns.emplace_back(std::move(ir_node));

                continue;
            }
        }

        // FPU relop...
        if (i < ins.size() - 4)
        {
            const auto& i2 = ins[i + 1];
            const auto& i3 = ins[i + 2];
            const auto& i4 = ins[i + 3];
            const auto& i5 = ins[i + 4];

            /*
               	fucompp
                fnstsw	ax
                sahf
                set	al
                movzx	%l,al
             */
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_FUCOMPP
                && i2.instruction.mnemonic == ZYDIS_MNEMONIC_FNSTSW && i2.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i2.operands[0].reg.value == ZYDIS_REGISTER_AX
                && i3.instruction.mnemonic == ZYDIS_MNEMONIC_SAHF
                && is_setc(i4.instruction.mnemonic)
                && i5.instruction.mnemonic == ZYDIS_MNEMONIC_MOVZX && i5.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i5.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER && i5.operands[1].reg.value == ZYDIS_REGISTER_AL
            )
            {
                auto reg = i5.operands[0].reg.value;
                // auto reg_ir = zydis_reg_to_ir(reg);
                assert(reg == ZYDIS_REGISTER_EAX);
#if PRINT_IN_INS
                auto reg_str = std::string_view(ZydisRegisterGetString(reg));
#endif

                ir_node.typ = EIR_Node::FSetEAX;

                [[maybe_unused]] std::string_view func = "_FPU_RELOP_UNK";
                // by first assembly
                // impossible to properly recover?
                switch(i4.instruction.mnemonic)
                {
                    case ZYDIS_MNEMONIC_SETZ:   func = "IR_FSET EQ"; ir_node.set_eax.cond = EIR_Cond::EQ; break;
                    case ZYDIS_MNEMONIC_SETNZ:  func = "IR_FSET NE"; ir_node.set_eax.cond = EIR_Cond::NE; break;
                    case ZYDIS_MNEMONIC_SETB:   func = "IR_FSET LT"; ir_node.set_eax.cond = EIR_Cond::LT; break;
                    case ZYDIS_MNEMONIC_SETNBE: func = "IR_FSET GT"; ir_node.set_eax.cond = EIR_Cond::GT; break;
                    case ZYDIS_MNEMONIC_SETBE:  func = "IR_FSET LE"; ir_node.set_eax.cond = EIR_Cond::LE; break;
                    case ZYDIS_MNEMONIC_SETNB:  func = "IR_FSET GE"; ir_node.set_eax.cond = EIR_Cond::GE; break;
                    default: break;
                }

#if PRINT_IN_INS
                std::print("{} {} @{:08X}\n", func, reg_str, offset);
#endif

                i += 5 - 1;
                assert(!has_reloc);
                last_i = i;

                irns.push_back(std::move(ir_node));

                continue;
            }
        }

        // FPU IR_FSGN
        // TODO(mrsteyk): replace with memcmp!!!
        /*
            i1  fldz
            i2  fucompp
            i3  fnstsw	ax
            i4  sahf
            i5  je	    SGNZERO0
            i6  fld1
            i7  jna	    SGNEND0
            i8  fchs
            i9  jmp	    SGNEND0
            i10 SGNZERO0: fldz
            SGNEND0:
         */
        if (i < ins.size() - 9)
        {
            const auto& i2 = ins[i + 1];
            const auto& i3 = ins[i + 2];
            const auto& i4 = ins[i + 3];
            const auto& i5 = ins[i + 4];
            const auto& i6 = ins[i + 5];
            const auto& i7 = ins[i + 6];
            const auto& i8 = ins[i + 7];
            const auto& i9 = ins[i + 8];
            const auto& i10 = ins[i + 9];

            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_FLDZ
                && i2.instruction.mnemonic == ZYDIS_MNEMONIC_FUCOMPP
                && i3.instruction.mnemonic == ZYDIS_MNEMONIC_FNSTSW && i3.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i3.operands[0].reg.value == ZYDIS_REGISTER_AX
                && i4.instruction.mnemonic == ZYDIS_MNEMONIC_SAHF
                // TODO(mrsteyk): symbol checks?
                && i5.instruction.mnemonic == ZYDIS_MNEMONIC_JZ
                && i6.instruction.mnemonic == ZYDIS_MNEMONIC_FLD1
                && i7.instruction.mnemonic == ZYDIS_MNEMONIC_JBE
                && i8.instruction.mnemonic == ZYDIS_MNEMONIC_FCHS
                && i9.instruction.mnemonic == ZYDIS_MNEMONIC_JMP
                && i10.instruction.mnemonic == ZYDIS_MNEMONIC_FLDZ
            )
            {
#if PRINT_IN_INS
                std::print("IR_FSGN @{:08X}\n", offset);
#endif

                i += 10 - 1;
                last_i = i;
                has_reloc = false;

                ir_node.typ = EIR_Node::IR_FSGN;
                irns.emplace_back(std::move(ir_node));

                continue;
            }
        }

        // Match one instruction stuff...
        {
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_LEA)
            {
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY)
                {
                    if (i1.operands[1].mem.base == ZYDIS_REGISTER_EBP)
                    {
                        auto reg = i1.operands[0].reg.value;
                        auto disp = -i1.operands[1].mem.disp.value;
                        if (disp < 0)
                        {
                            // TODO: assert
                            // Ergh, can happen naturally when you get arguments...
                            // std::print("IR_LEA_LOCAL MINUS\n");
                        }
#if PRINT_IN_INS
                        std::print("IR_LOCAL_LEA {} {} @{:08X}\n", ZydisRegisterGetString(reg), disp, offset);
#endif

                        // LEA reg, [ebp-off]
                        ir_node.typ = EIR_Node::RegLeaLocal;
                        ir_node.reg_stack.reg = zydis_reg_to_ir(reg);
                        ir_node.reg_stack.disp = (int32_t)disp;
                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                    else if (i1.operands[1].mem.base == ZYDIS_REGISTER_ESP)
                    {
                        auto reg = i1.operands[0].reg.value;
                        auto disp = i1.operands[1].mem.disp.value;
#if PRINT_IN_INS
                        std::print("IR_LEA_ARG {} {} @{:08X}\n", ZydisRegisterGetString(reg), disp, offset);
#endif
                        if (disp < 0)
                        {
                            assert(false && "IR_LEA_ARG MINUS");
                        }

                        // LEA reg, [esp+off]
                        ir_node.typ = EIR_Node::RegLeaArg;
                        ir_node.reg_stack.reg = zydis_reg_to_ir(reg);
                        ir_node.reg_stack.disp = (int32_t)disp;
                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                }
            }

            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_MOV)
            {
                // Those can also be move to mem with IR_LOCAL's?
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY && i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER)
                {
                    if (i1.operands[0].mem.base == ZYDIS_REGISTER_EBP && i1.operands[0].mem.disp.value <= 0)
                    {
                        auto reg = i1.operands[1].reg.value;
                        auto disp = -i1.operands[0].mem.disp.value;
#if PRINT_IN_INS
                        std::print("_PUSH_REG {} {} @{:08X}\n", ZydisRegisterGetString(reg), disp, i1.offset);
#endif

                        // MOV [ebp-off], reg
                        ir_node.typ = EIR_Node::PushReg;
                        ir_node.push_pop_reg.reg = zydis_reg_to_ir(reg);
                        ir_node.push_pop_reg.off = disp;
                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                }
                if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER)
                {
                    if (i1.operands[1].mem.base == ZYDIS_REGISTER_EBP && i1.operands[1].mem.disp.value <= 0)
                    {
                        auto reg = i1.operands[0].reg.value;
                        auto disp = -i1.operands[1].mem.disp.value;
#if PRINT_IN_INS
                        std::print("_POP_REG {} {} @{:08X}\n", ZydisRegisterGetString(reg), disp, i1.offset);
#endif

                        ir_node.typ = EIR_Node::PopReg;
                        ir_node.push_pop_reg.reg = zydis_reg_to_ir(reg);
                        ir_node.push_pop_reg.off = disp;
                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                }

                // _STACK_STORE ARG
                // _STACK_STORE LOCAL
                // I will bend the rules a little bit, theres only one way to store arguments
                // by diferrentiating this IR_MOVE thing.
                // This is encoded as IR_MOVE still...
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY)
                {
                    if (i1.operands[0].mem.base == ZYDIS_REGISTER_ESP || i1.operands[0].mem.base == ZYDIS_REGISTER_EBP)
                    {
                        bool is_arg = i1.operands[0].mem.base == ZYDIS_REGISTER_ESP;
#if PRINT_IN_INS
                        std::string_view f = is_arg ? "_STACK_STORE ARG" : "_STACK_STORE LOCAL";
#endif
                        auto disp = i1.operands[0].mem.disp.value;
                        if (!is_arg) disp = -disp;

                        ir_node.typ = EIR_Node::MoveGeneric;
                        ir_node.move_generic.op_to = {
                            .typ = is_arg ? EIROperand::ARG : EIROperand::LOCAL,
                            .stack_off = (int)disp,
                        };

#if PRINT_IN_INS
                        std::string l_op = "LUNK";
#endif
                        if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                        {
                            if (has_reloc)
                            {
#if PRINT_IN_INS
                                l_op = r->r.symbol_name;
#endif
                                has_reloc = false;

                                ir_node.move_generic.op_from = {
                                    .typ = EIROperand::GLOBAL,
                                    .symbol_name = r->r.symbol_name,
                                };
                            }
                            else {
#if PRINT_IN_INS
                                l_op = std::to_string((uint32_t)i1.operands[1].imm.value.u);
#endif

                                ir_node.move_generic.op_from = {
                                    .typ = EIROperand::CONSTANT,
                                    .constant = (uint32_t)i1.operands[1].imm.value.u,
                                };
                            }
                        }
                        else if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER)
                        {
#if PRINT_IN_INS
                            l_op = ZydisRegisterGetString(i1.operands[1].reg.value);
#endif

                            ir_node.move_generic.op_from = {
                                .typ = EIROperand::REGISTER,
                                .reg = zydis_reg_to_ir(i1.operands[1].reg.value),
                            };
                        }

#if PRINT_IN_INS
                        std::print("{} {}, {} @{:08X}\n", f, disp, l_op, offset);
#endif

                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                }

                // IR_MEM aka load from pointer@symbol into register
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER
                    && i1.operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY && i1.operands[1].mem.base == ZYDIS_REGISTER_NONE && i1.operands[1].mem.index == ZYDIS_REGISTER_NONE
                    && i1.operands[1].mem.disp.value == 0
                )
                {
                    // TODO: assert(has_reloc)
                    // TODO: assert(disp == 0)?

                    auto reg = i1.operands[0].reg.value;
                    const auto symbol_name = r->r.symbol_name;

#if PRINT_IN_INS
                    std::print("IR_MEM {} [{}] @{:08X}\n", ZydisRegisterGetString(reg), symbol_name, offset);
#endif

                    ir_node.typ = EIR_Node::MoveGeneric;
                    ir_node.move_generic.op_to = {
                        .typ = EIROperand::REGISTER,
                        .reg = zydis_reg_to_ir(reg),
                    };
                    ir_node.move_generic.op_from = {
                        .typ = EIROperand::GLOBAL_DEREF,
                        .symbol_name = symbol_name,
                    };
                    irns.emplace_back(std::move(ir_node));

                    has_reloc = false;
                    continue;
                }
                // IR_MEM but this time from arbitrary register
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER
                    && i1.operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY && i1.operands[1].mem.base != ZYDIS_REGISTER_NONE && i1.operands[1].mem.index == ZYDIS_REGISTER_NONE
                    && i1.operands[1].mem.disp.value == 0
                )
                {
                    // TODO: assert(disp == 0)?

                    auto reg = i1.operands[0].reg.value;
                    auto reg_ptr = i1.operands[1].mem.base;

#if PRINT_IN_INS
                    std::print("IR_MEM_REG {} [{}] @{:08X}\n", ZydisRegisterGetString(reg), ZydisRegisterGetString(reg_ptr), offset);
#endif

                    ir_node.typ = EIR_Node::MoveGeneric;
                    ir_node.move_generic.op_to = {
                        .typ = EIROperand::REGISTER,
                        .reg = zydis_reg_to_ir(reg),
                    };
                    ir_node.move_generic.op_from = {
                        .typ = EIROperand::REGISTER_PTR,
                        .reg = zydis_reg_to_ir(reg_ptr),
                    };
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }

                // Move into reg
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER)
                {
                    auto reg = i1.operands[0].reg.value;

                    // IR_MOVE_LOCAL
                    if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY && i1.operands[1].mem.base == ZYDIS_REGISTER_EBP)
                    {
                        // TODO: assert(index == NONE)
                        auto disp = -i1.operands[1].mem.disp.value;

#if PRINT_IN_INS
                        std::print("IR_MOVE_LOCAL {} {} @{:08X}\n", ZydisRegisterGetString(reg), disp, offset);
#endif

                        ir_node.typ = EIR_Node::MoveGeneric;
                        ir_node.move_generic.op_to = {
                            .typ = EIROperand::REGISTER,
                            .reg = zydis_reg_to_ir(reg),
                        };
                        ir_node.move_generic.op_from = {
                            .typ = EIROperand::LOCAL,
                            .stack_off = (int32_t)disp,
                        };

                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                }

                // MOVE TO MEM
                // MOV [mem], ???
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY)
                {
                    ir_node.typ = EIR_Node::MoveGeneric;

#if PRINT_IN_INS
                    std::string mem_op = "MUNK";
#endif
                    if (i1.operands[0].mem.base == ZYDIS_REGISTER_ESP)
                    {
                        auto disp = i1.operands[0].mem.disp.value;
                        // std::print("IR_MOVE IR_ARG {} @{:08X}\n", disp, offset);
                        // continue;
#if PRINT_IN_INS
                        mem_op = std::format("IR_ARG[{}]", disp);
#endif

                        ir_node.move_generic.op_to = {
                            .typ = EIROperand::ARG,
                            .stack_off = (int)disp,
                        };
                    }
                    else if (i1.operands[0].mem.base == ZYDIS_REGISTER_EBP)
                    {
                        auto disp = -i1.operands[0].mem.disp.value;
#if PRINT_IN_INS
                        mem_op = std::format("IR_LOCAL[{}]", disp);
#endif

                        ir_node.move_generic.op_to = {
                            .typ = EIROperand::LOCAL,
                            .stack_off = (int)disp,
                        };
                    }
                    else if (i1.operands[0].mem.base == ZYDIS_REGISTER_NONE && has_reloc)
                    {
#if PRINT_IN_INS
                        mem_op = std::format("IR_GLOBAL[{}]", r->r.symbol_name);
#endif
                        has_reloc = false;

                        ir_node.move_generic.op_to = {
                            .typ = EIROperand::GLOBAL,
                            .symbol_name = r->r.symbol_name,
                        };
                    }
                    else if (i1.operands[0].mem.base != ZYDIS_REGISTER_NONE && i1.operands[0].mem.index == ZYDIS_REGISTER_NONE && i1.operands[0].mem.disp.value == 0)
                    {
#if PRINT_IN_INS
                        mem_op = std::format("IR_MEM[{}]", ZydisRegisterGetString(i1.operands[0].mem.base));
#endif

                        ir_node.move_generic.op_to = {
                            .typ = EIROperand::REGISTER_PTR,
                            .reg = zydis_reg_to_ir(i1.operands[0].mem.base),
                        };
                    }
                    else {
                        // WTF?
                        assert(false);
                    }

#if PRINT_IN_INS
                    std::string l_op = "LUNK";
#endif
                    if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                    {
#if PRINT_IN_INS
                        l_op = std::to_string((uint32_t)i1.operands[1].imm.value.u);
#endif
                        // hold on, can it move relocations?

                        // For now assume it's a real constant...
                        ir_node.move_generic.op_from = {
                            .typ = EIROperand::CONSTANT,
                            .constant = (uint32_t)i1.operands[1].imm.value.u,
                        };
                    }
                    else if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER)
                    {
#if PRINT_IN_INS
                        l_op = ZydisRegisterGetString(i1.operands[1].reg.value);
#endif

                        ir_node.move_generic.op_from = {
                            .typ = EIROperand::REGISTER,
                            .reg = zydis_reg_to_ir(i1.operands[1].reg.value),
                        };
                    }

#if PRINT_IN_INS
                    std::print("IR_MOVE {}, {} @{:08X}\n", mem_op, l_op, offset);
#endif

                    irns.emplace_back(std::move(ir_node));

                    continue;
                }

                // MOV reg, IMM32
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                {
                    // IR_CONST
                    if (!has_reloc)
                    {
                        auto reg = i1.operands[0].reg.value;
                        auto c = (uint32_t)i1.operands[1].imm.value.u;
#if PRINT_IN_INS
                        std::print("IR_CONST {}, {:08X} @{:08X}\n", ZydisRegisterGetString(reg), c, offset);
#endif

                        ir_node.typ = EIR_Node::MoveGeneric;
                        ir_node.move_generic.op_to = {
                            .typ = EIROperand::REGISTER,
                            .reg = zydis_reg_to_ir(reg),
                        };
                        ir_node.move_generic.op_from = {
                            .typ = EIROperand::CONSTANT,
                            .constant = c,
                        };
                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                    else {
                        // IR_GLOBAL
                        auto reg = i1.operands[0].reg.value;
#if PRINT_IN_INS
                        std::print("IR_GLOBAL {}, {} @{:08X}\n", ZydisRegisterGetString(reg), r->r.symbol_name, offset);
#endif

                        assert(has_reloc);
                        has_reloc = false;

                        ir_node.typ = EIR_Node::MoveGeneric;
                        ir_node.move_generic.op_to = {
                            .typ = EIROperand::REGISTER,
                            .reg = zydis_reg_to_ir(reg),
                        };
                        ir_node.move_generic.op_from = {
                            .typ = EIROperand::GLOBAL,
                            .symbol_name = r->r.symbol_name,
                        };
                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                }
            }

            // This usually means there's an argframe requirement (stdcall func bs)
            // I have never seen this to be positive.
            // Should be amalgamated into pushes of something onto the stack?
            if ((i1.instruction.mnemonic == ZYDIS_MNEMONIC_SUB || i1.instruction.mnemonic == ZYDIS_MNEMONIC_ADD)
                && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[0].reg.value == ZYDIS_REGISTER_ESP
                && i1.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE
            )
            {
                auto esp_off = i1.operands[1].imm.value.s;
                if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_SUB)
                {
                    esp_off = -esp_off;
                }

#if PRINT_IN_INS
                std::print("_FIX_ESP {}{} @{:08X}\n", esp_off >= 0 ? "+" : "", esp_off, offset);
#endif

                ir_node.typ = EIR_Node::FIX_ESP;
                ir_node.fix_esp = esp_off;
                irns.emplace_back(std::move(ir_node));

                continue;
            }

            // I can't differentiate between them properly just yet
            // IR_JSR/IR_CALL
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_CALL)
            {
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[0].reg.value == ZYDIS_REGISTER_EAX)
                {
#if PRINT_IN_INS
                    std::print("_CALL_LOCAL @{:08X}\n", offset);
#endif
                    ir_node.typ = EIR_Node::CallEAX;
                    irns.emplace_back(std::move(ir_node));

                    continue;
                }
                std::string_view n = "UNK";
                std::string_view t = "";
                if (has_reloc)
                {
                    n = r->r.symbol_name;

                    if (r->foreign) t = "_FOREIGN";
                }
                else {
                    // TODO: assert
                    t = "_UNK";
                }
#if PRINT_IN_INS
                std::print("_CALL{} {} @{:08X}\n", t, n, offset);
#endif
                has_reloc = false;

                ir_node.typ = EIR_Node::Call;
                ir_node.call.symbol_name = r->r.symbol_name;
                // ir_node.call.num_args = -1;
                ir_node.call.foreign = r->foreign;
                irns.emplace_back(std::move(ir_node));

                continue;
            }

            // JMP
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_JMP)
            {
                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                {
                    if (has_reloc && !r->foreign)
                    {
                        auto s = syms.find(r->r.symbol_name);
                        if (s != syms.end())
                        {
                            if (s->second.rva == (offset + 5))
                            {
                                // Effectively a no-op?
                                has_reloc = false;
                                // std::print("_JMP_NOP {:08X}\n", offset);
                                ignore_size_check = true;
                                continue;
                            }
                        }
                    }

                    if (has_reloc && !r->foreign)
                    {
                        has_reloc = false;
#if PRINT_IN_INS
                        std::print("_JMP {} {:08X}\n", r->r.symbol_name, offset);
#endif
                        assert(!r->foreign);
                        ir_node.typ = EIR_Node::Jump;
                        ir_node.symbol_name = r->r.symbol_name;
                        irns.emplace_back(std::move(ir_node));

                        continue;
                    }
                }
            }

            // COND JUMPS
            if (is_cond_jmp(i1.instruction.mnemonic) && i1.operands[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
            {
                std::string_view func = "_JCC_UNK";
                ir_node.typ = EIR_Node::JCC;
                switch (i1.instruction.mnemonic)
                {
                    case ZYDIS_MNEMONIC_JZ:   func = "_JCC EQ"; ir_node.jcc.cond = EIR_Cond::EQ; break;
                    case ZYDIS_MNEMONIC_JNZ:  func = "_JCC NE"; ir_node.jcc.cond = EIR_Cond::NE; break;
                    case ZYDIS_MNEMONIC_JL:   func = "_JCC LT"; ir_node.jcc.cond = EIR_Cond::LT; break;
                    case ZYDIS_MNEMONIC_JNLE: func = "_JCC GT"; ir_node.jcc.cond = EIR_Cond::GT; break;
                    case ZYDIS_MNEMONIC_JLE:  func = "_JCC LE"; ir_node.jcc.cond = EIR_Cond::LE; break;
                    case ZYDIS_MNEMONIC_JNL:  func = "_JCC GE"; ir_node.jcc.cond = EIR_Cond::GE; break;
                    default: assert(false); break;
                    // default: break;
                }

                assert(has_reloc);
#if PRINT_IN_INS
                std::print("{} {} @{:08X}\n", func, r->r.symbol_name, offset);
#endif

                has_reloc = false;

                assert(!r->foreign);
                ir_node.jcc.symbol_name = r->r.symbol_name;
                irns.emplace_back(std::move(ir_node));

                continue;
            }

            // Move reg, used internally
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_MOV
                && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER
            )
            {
                auto r1 = i1.operands[0].reg.value;
                auto r2 = i1.operands[1].reg.value;
#if PRINT_IN_INS
                std::print("_MOVE_REG {} {} @{:08X}\n", ZydisRegisterGetString(r1), ZydisRegisterGetString(r2), offset);
#endif
                ir_node.typ = EIR_Node::MoveGeneric;
                ir_node.move_generic.op_to = {
                    .typ = EIROperand::REGISTER,
                    .reg = zydis_reg_to_ir(r1),
                };
                ir_node.move_generic.op_from = {
                    .typ = EIROperand::REGISTER,
                    .reg = zydis_reg_to_ir(r2),
                };
                irns.emplace_back(std::move(ir_node));

                continue;
            }

            // Swap regs, used internally.
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_XCHG
                && i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER && i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER
            )
            {
                auto r1 = i1.operands[0].reg.value;
                auto r2 = i1.operands[1].reg.value;

#if PRINT_IN_INS
                std::print("_SWAP_REG {} {} @{:08X}\n", ZydisRegisterGetString(r1), ZydisRegisterGetString(r2), offset);
#endif

                ir_node.typ = EIR_Node::SwapReg;
                ir_node.swap_reg.r1 = zydis_reg_to_ir(r1);
                ir_node.swap_reg.r2 = zydis_reg_to_ir(r2);
                irns.emplace_back(std::move(ir_node));

                continue;
            }

            // cmp is done by genCompare
            // Impossible to tell if it's negated or not
            // because in munch it all depends on if you jump true or jump false
            // this information is impossible to recover.
            if (i1.instruction.mnemonic == ZYDIS_MNEMONIC_CMP)
            {
#if PRINT_IN_INS
                std::string mem_wow;
                std::string const_wow;
                std::string_view sl = "LUNK";
                std::string_view sr = "RUNK";
#endif

                ir_node.typ = EIR_Node::CMP;

                if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_MEMORY)
                {
#if PRINT_IN_INS
                    sl = "LMEMUNK";
#endif
                    if (has_reloc)
                    {
#if PRINT_IN_INS
                        sl = r->r.symbol_name;
#endif

                        ir_node.cmp_operands[0] = {
                            .typ = EIROperand::GLOBAL_DEREF,
                            .symbol_name = r->r.symbol_name,
                        };
                    }
                    else if (i1.operands[0].mem.base == ZYDIS_REGISTER_ESP)
                    {
#if PRINT_IN_INS
                        auto disp = i1.operands[0].mem.disp.value;
                        mem_wow = std::format("IR_ARG[{}]", disp);
                        sl = mem_wow;
#endif

                        ir_node.cmp_operands[0] = {
                            .typ = EIROperand::ARG,
                            .stack_off = (int32_t)i1.operands[0].mem.disp.value,
                        };
                    }
                    else if (i1.operands[0].mem.base == ZYDIS_REGISTER_EBP)
                    {
#if PRINT_IN_INS
                        auto disp = -i1.operands[0].mem.disp.value;
                        mem_wow = std::format("IR_LOCAL[{}]", disp);
                        sl = mem_wow;
#endif
                        ir_node.cmp_operands[0] = {
                            .typ = EIROperand::LOCAL,
                            .stack_off = (int32_t)-i1.operands[0].mem.disp.value,
                        };
                    }
                    has_reloc = false;
                }
                else if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER)
                {
#if PRINT_IN_INS
                    sl = ZydisRegisterGetString(i1.operands[0].reg.value);
#endif
                    ir_node.cmp_operands[0] = {
                        .typ = EIROperand::REGISTER,
                        .reg = zydis_reg_to_ir(i1.operands[0].reg.value),
                    };
                }
                else if (i1.operands[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                {
                    // This is impossible?

#if 0
                    const_wow = std::to_string((uint32_t)i1.operands[0].imm.value.u);
                    sl = const_wow;

                    ir_node.cmp_operands[0] = {
                        .typ = EIROperand::CONSTANT,
                        .constant = (uint32_t)i1.operands[0].imm.value.u,
                    };
#else
#if PRINT_IN_INS
                    std::print("ASSERT IMPOSSIBLE CMP @{:08X}\n", offset);
#endif
                    assert(false);
#endif
                }

                if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY)
                {
#if PRINT_IN_INS
                    sr = "RMEMUNK";
#endif
                    assert(i1.operands[1].mem.index == ZYDIS_REGISTER_NONE);

                    if (i1.operands[1].mem.base == ZYDIS_REGISTER_NONE && has_reloc)
                    {
#if PRINT_IN_INS
                        sr = r->r.symbol_name;
#endif

                        ir_node.cmp_operands[1] = {
                            .typ = EIROperand::GLOBAL_DEREF,
                            .symbol_name = r->r.symbol_name,
                        };
                        has_reloc = false;
                    }
                    else if (i1.operands[1].mem.base == ZYDIS_REGISTER_EBP)
                    {
                        auto disp = (int32_t)-i1.operands[1].mem.disp.value;

#if PRINT_IN_INS
                        mem_wow = std::format("LOCAL({})", disp);
                        sr = mem_wow;
#endif

                        ir_node.cmp_operands[1] = {
                            .typ = EIROperand::LOCAL,
                            .stack_off = disp,
                        };
                    }
                    else if (i1.operands[1].mem.base == ZYDIS_REGISTER_ESP)
                    {
                        auto disp = (int32_t)i1.operands[1].mem.disp.value;

#if PRINT_IN_INS
                        mem_wow = std::format("ARG({})", disp);
                        sr = mem_wow;
#endif

                        ir_node.cmp_operands[1] = {
                            .typ = EIROperand::ARG,
                            .stack_off = disp,
                        };
                    }
                    else if (i1.operands[1].mem.base != ZYDIS_REGISTER_NONE && i1.operands[1].mem.disp.value == 0)
                    {
#if PRINT_IN_INS
                        mem_wow = std::format("[{}]", ZydisRegisterGetString(i1.operands[1].mem.base));
                        sr = mem_wow;
#endif

                        ir_node.cmp_operands[1] = {
                            .typ = EIROperand::REGISTER_PTR,
                            .reg = zydis_reg_to_ir(i1.operands[1].mem.base),
                        };
                    }
                    else
                    {
                        if (ZYAN_SUCCESS(ZydisFormatterFormatInstruction(&zf, &ins[i].instruction, ins[i].operands, ZYDIS_MAX_OPERAND_COUNT, zf_text, sizeof(zf_text), 0, 0)))
                        {
                            std::print("\tRMEMUNK: {} {}\n", (const char*)zf_text, has_reloc);
                        }
                    }

                    assert(!has_reloc);
                }
                else if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_REGISTER)
                {
#if PRINT_IN_INS
                    sr = ZydisRegisterGetString(i1.operands[1].reg.value);
#endif

                    ir_node.cmp_operands[1] = {
                        .typ = EIROperand::REGISTER,
                        .reg = zydis_reg_to_ir(i1.operands[1].reg.value),
                    };
                }
                else if (i1.operands[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
                {
#if PRINT_IN_INS
                    const_wow = std::to_string((uint32_t)i1.operands[1].imm.value.u);
                    sr = const_wow;
#endif

                    ir_node.cmp_operands[1] = {
                        .typ = EIROperand::CONSTANT,
                        .constant = (uint32_t)i1.operands[1].imm.value.u,
                    };
                }

#if PRINT_IN_INS
                std::print("_CMP {} {} @{:08X}\n", sl, sr, offset);
#endif

                irns.emplace_back(std::move(ir_node));

                continue;
            }
        }

        // Unhandled instruction stream.
        {
            if (!ZYAN_SUCCESS(ZydisFormatterFormatInstruction(&zf, &ins[i].instruction, ins[i].operands, ZYDIS_MAX_OPERAND_COUNT, zf_text, sizeof(zf_text), 0, 0)))
            {
#if PRINT_IN_INS
                std::print("Epic Zydis fail format!\n");
#endif
                assert(false && "Zyan format");
                return;
            }

#if PRINT_IN_INS
            // std::print("Unhandled: {} @{:08X} {}\n", (const char*)zf_text, offset, has_reloc ? "INS HAS RELOC" : "");
            std::print("Unhandled: {} {}\n", (const char*)zf_text, has_reloc ? "INS HAS RELOC" : "");
#endif
            has_reloc = false;
            last_was_unhandled = true;

            // SCREAM REEEEEE
        }
    }

    // Reset instruction stream...
    // Free's around 1 gig.
    ins = decltype(ins)();

    {
        auto irns_size = irns.size();
        auto irns_size_bytes = irns_size * sizeof(irns[0]);
        std::print("Instruction stream parse end | {} elems {} bytes ({} KB, {} MB)\n", irns_size, irns_size_bytes, irns_size_bytes>>10, irns_size_bytes>>20);
    }

    // return;

    //- Optimise!!!
    {
        #define PRINT_IN_OPT 1
        auto before_optimise_size = irns.size();

        bool cont = 1;
        auto ir_last_enter = 0;
        while(cont)
        {
            cont = 0;

            for (auto ir = irns.begin() + ir_last_enter; ir != irns.end(); ++ir)
            {
                if (ir->typ == EIR_Node::Enter)
                {
                    ir_last_enter = ir - irns.begin();
                }

                // Do not remove things at symbol starts for now.
                if (ir->sym_def_len) continue;

                bool write_at_least_one = false;
                bool to_remove = true;

                static std::array<EIR_Node, 15> blacklist = {
                    EIR_Node::Enter,
                    EIR_Node::Leave,
                    EIR_Node::FIX_ESP,

                    EIR_Node::Call,
                    EIR_Node::CallEAX,

                    EIR_Node::Jump,
                    EIR_Node::JumpC,
                    EIR_Node::JCC,

                    EIR_Node::CMP,

                    // TODO(mrsteyk): figure out how to check for those maybe one day...
                    EIR_Node::IR_CAST,
                    EIR_Node::IR_FCAST,
                    EIR_Node::_LOAD_FLOAT,
                    EIR_Node::_FLOAT_TO_REG,
                    EIR_Node::FSetEAX,
                    EIR_Node::IR_FSGN,
                };

                if (std::find(blacklist.begin(), blacklist.end(), ir->typ) != blacklist.end())
                {
                    continue;
                }

                if (ir->typ == EIR_Node::MoveGeneric && ir->move_generic.op_from.typ == EIROperand::REGISTER)
                {
                    auto prev = ir - 1;
                    // MoveGeneric REG, ... && MoveGeneric ..., REG
                    if (prev->typ == EIR_Node::MoveGeneric && prev->move_generic.op_to.typ == EIROperand::REGISTER
                        && prev->move_generic.op_to.reg == ir->move_generic.op_from.reg
                        // Make sure that the register we are trying to coalesce doesn't get read in previous...
                        && !IR_Node_reads_reg(*prev, ir->move_generic.op_from.reg)
                    )
                    {
                        #if PRINT_IN_OPT
                        std::print("Coalesce `{}` and `{}` into ", IR_Node_to_string(*ir), IR_Node_to_string(*prev));
                        #endif
                        ir->move_generic.op_from = prev->move_generic.op_from;
                        #if PRINT_IN_OPT
                        std::print("{}\n", IR_Node_to_string(*ir));
                        #endif
                        cont = 1;
                    }
                    else if (prev->typ == EIR_Node::PopReg && prev->push_pop_reg.reg == ir->move_generic.op_from.reg)
                    {
                        // ergh, I have to think about it...

                        #if PRINT_IN_OPT
                        std::print("Coalesce `{}` and `{}` into ", IR_Node_to_string(*ir), IR_Node_to_string(*prev));
                        #endif
                        ir->move_generic.op_from = {
                            .typ = EIROperand::LOCAL,
                            .stack_off = prev->push_pop_reg.off,
                        };
                        #if PRINT_IN_OPT
                        std::print("{}\n", IR_Node_to_string(*ir));
                        #endif
                        cont = 1;
                    }
                }

                for (auto reg : { EIRReg::EAX, EIRReg::EBX, EIRReg::ECX, EIRReg::EDX, EIRReg::EDI, EIRReg::ESI })
                {
                    if (!to_remove) break;

                    if (IR_Node_writes_reg(*ir, reg))
                    {
                        write_at_least_one = true;

                        auto first_write = ir + 1;
                        for (; first_write != irns.end(); ++first_write)
                        {
                            if (IR_Node_writes_reg(*first_write, reg))
                            {
                                break;
                            }
                        }
                        if (first_write == irns.end())
                        {
                            // Just to be safe...
                            to_remove = false;
                            continue;
                        }
                        if (IR_Node_reads_reg(*first_write, reg))
                        {
                            // Just to be safe...
                            to_remove = false;
                            continue;
                        }

                        auto first_read = ir + 1;
                        for (; first_read != first_write; ++first_read)
                        {
                            if (IR_Node_reads_reg(*first_read, reg))
                            {
                                break;
                            }
                        }
                        if (first_read != first_write)
                        {
                            // Just to be safe...
                            to_remove = false;
                            continue;
                        }

                        // Now we can consider it for removal
                        // to_remove = to_remove && true;
                    }
                }

                if (write_at_least_one && to_remove)
                {
                    bool skip_print = false;

                    if (ir->typ == EIR_Node::MoveGeneric && ir->move_generic.op_to.typ == EIROperand::REGISTER && ir->move_generic.op_to.reg == EIRReg::EAX)
                    {
                        skip_print = true;
                    }
                    if (ir->typ == EIR_Node::PopReg && ir->push_pop_reg.reg == EIRReg::EAX)
                    {
                        skip_print = true;
                    }

                    if (!skip_print)
                    {
                        #if PRINT_IN_OPT
                        std::print("Removing potentially useless `{}` @{:08X}?\n", IR_Node_to_string(*ir), ir->offset);
                        #endif
                    }
                    ir = irns.erase(ir) - 1;
                    cont = 1;
                    continue;
                }

                // Not removed, continue

                // Special case for PushReg
                if (ir->typ == EIR_Node::PushReg)
                {
                    bool to_remove = true;
                    const auto ir_off = ir->push_pop_reg.off;
                    auto i = ir + 1;
                    for (; i != irns.end(); ++i)
                    {
                        // End of function
                        if (i->typ == EIR_Node::Leave)
                        {
                            // Just in case...
                            // to_remove = false;
                            break;
                        }
                        // Overwrites
                        if (i->typ == EIR_Node::PushReg && i->push_pop_reg.off == ir_off)
                        {
                            break;
                        }
                        // We have seen a matching pop, don't remove!
                        if (i->typ == EIR_Node::PopReg && i->push_pop_reg.off == ir_off)
                        {
                            to_remove = false;
                            break;
                        }
                        // There's a reference to this address...
                        if (i->typ == EIR_Node::RegLeaLocal && i->reg_stack.disp >= ir_off)
                        {
                            to_remove = false;
                            break;
                        }
                        if (i->typ == EIR_Node::MoveGeneric)
                        {
                            const auto& mg = i->move_generic;
                            // Overwrite
                            if (mg.op_to.typ == EIROperand::LOCAL && mg.op_to.stack_off == ir_off)
                            {
                                break;
                            }
                            // Read from this offset...
                            if (mg.op_from.typ == EIROperand::LOCAL && mg.op_from.stack_off == ir_off)
                            {
                                to_remove = false;
                                break;
                            }
                        }
                    }

                    if (to_remove)
                    {
                        bool skip_print = false;

                        if (ir->push_pop_reg.reg == EIRReg::EAX)
                        {
                            skip_print = true;
                        }

                        if (!skip_print)
                        {
                            #if PRINT_IN_OPT
                            // std::print("Removing potentially useless PushReg `{}` @{:08X}? Didn't find PopReg for this offset or it was overwritten, basis for removal was `{}`\n", IR_Node_to_string(*ir), ir->offset, IR_Node_to_string(*i));
                            std::print("Removing potentially useless PushReg `{}` @{:08X}? basis for removal was `{}`\n", IR_Node_to_string(*ir), ir->offset, IR_Node_to_string(*i));
                            #endif
                        }
                        ir = irns.erase(ir) - 1;
                        cont = 1;
                        continue;
                    }
                }
            }
        }

        {
            auto irns_size = irns.size();
            auto irns_size_bytes = irns_size * sizeof(irns[0]);
            std::print("After optimise: {} elems {} bytes ({} KB, {} MB) | removed {} elems\n", irns_size, irns_size_bytes, irns_size_bytes>>10, irns_size_bytes>>20, before_optimise_size - irns_size);
        }
    }

    //- Rewriting
    std::print("Start rewriting...\n");
    std::unordered_map<std::string_view, std::string_view> str_dedup;
    // Ignore those symbols when rewriting.
    std::vector<uint32_t> syms_to_ignore;
    size_t str_rewrites = 0;
    size_t str_rewrites_bytes = 0;
    for (auto ir = irns.begin(); ir != irns.end(); ++ir)
    {
        // IR_GLOBAL + _STACK_STORE + _CALL_FOREIGN __bbStrConst
        if (ir->typ == EIR_Node::MoveGeneric && ir->move_generic.op_to.typ == EIROperand::REGISTER && ir->move_generic.op_from.typ == EIROperand::GLOBAL)
        {
            size_t left = irns.end() - ir;
            if (left > 2)
            {
                auto ir2 = ir + 1;
                auto ir3 = ir + 2;

                if (ir3->typ == EIR_Node::Call && ir3->call.foreign && ir3->call.symbol_name == "__bbStrConst"
                    && ir2->typ == EIR_Node::MoveGeneric && ir2->move_generic.op_to.typ == EIROperand::ARG && ir2->move_generic.op_to.stack_off == 0 && ir2->move_generic.op_from.typ == EIROperand::REGISTER && ir2->move_generic.op_from.reg == ir->move_generic.op_to.reg
                )
                {
                    auto str_sym = syms.find(ir->move_generic.op_from.symbol_name);
                    assert(str_sym != syms.end());

                    auto str_ptr = code_orig.data() + str_sym->second.rva;
                    auto str_view = std::string_view((const char*)str_ptr);

                    auto s = str_dedup.find(str_view);
                    if (s == str_dedup.end())
                    {
                        // Save, first time we found this string.
                        str_dedup[str_view] = str_sym->second.name;
                    }
                    else {
                        // Rewrite.
                        str_sym->second = syms.find(s->second)->second;
                        ir->move_generic.op_from.symbol_name = s->second;
                        str_rewrites++;
                        str_rewrites_bytes += 1 + str_view.length();

                        size_t i = 0;
                        for (; i != syms_.size(); ++i)
                        {
                            if (syms_[i].name == s->second)
                            {
                                break;
                            }
                        }
                        assert(i < syms_.size());
                        syms_to_ignore.push_back((uint32_t)i);
                    }
                }
            }
        }
    }
    std::print("End rewriting... (string: {}, {})\n", str_rewrites, str_rewrites_bytes);

    // We are done with everything that changes the array.
    irns.shrink_to_fit();

    //- Now it's time to print every node again...
    for (const auto& ir_node : irns)
    {
        if (ir_node.typ == EIR_Node::Enter)
        {
            std::print("\n\n");
        }
        for(int i = 0; i < ir_node.sym_def_len; ++i)
        {
            const auto& s = syms_[sym_def_runs[ir_node.sym_def_start + i]];
            std::print("\t{}: // LABEL\n", s.name);
        }

        auto s = IR_Node_to_string(ir_node);
        auto ss = IR_Node_uses_symbols(ir_node) ? " USES SYMBOLS" : "";
        std::print("{} @{:08X}{}\n", s, ir_node.offset, ss);

        for (auto reg : { EIRReg::EAX, EIRReg::EBX, EIRReg::ECX, EIRReg::EDX, EIRReg::EDI, EIRReg::ESI })
        {
            auto reads = IR_Node_reads_reg(ir_node, reg);
            auto writes = IR_Node_writes_reg(ir_node, reg);
            auto reg_str = EIRReg_to_string(reg);
            if (reads && writes)
            {
                std::print(" - Reads/writes {}\n", reg_str);
            }
            else if (!reads && writes)
            {
                std::print(" - Writes {}\n", reg_str);
            }
            else if (reads && !writes)
            {
                std::print(" - Reads {}\n", reg_str);
            }
        }
    }

    {
        auto irns_size = irns.size();
        auto irns_size_bytes = irns_size * sizeof(irns[0]);
        std::print("End result of IR: {} elems {} bytes ({} KB, {} MB)\n", irns_size, irns_size_bytes, irns_size_bytes>>10, irns_size_bytes>>20);
    }

    std::vector<uint8_t> out;
    out.reserve(code_orig.size_bytes());
    // std::vector<Symbol> local_syms;
    // {
    //     for (const auto& s : syms_)
    //     {

    //     }
    // }
    std::vector<std::string_view> foreign_syms;
    {
        // Since I rename relocations and symbols I do this...
        std::unordered_set<std::string_view> foreign_symbols;
        for (const auto& r : relocs)
        {
            if (!r.foreign) continue;

            foreign_symbols.insert(r.r.symbol_name);
        }

        for (const auto& s : foreign_symbols)
        {
            foreign_syms.push_back(s);
        }
        std::sort(foreign_syms.begin(), foreign_syms.end());
    }
    for (const auto& ir_node : irns)
    {
        IRNode_encode(out, ir_node, syms_, foreign_syms);
        // TODO(mrsteyk): track used symbols...
    }
    out.shrink_to_fit();

    std::vector<uint8_t> data;
    for (size_t i = 0; i < syms_.size() - 1; ++i)
    {
        const auto start = syms_[i].rva;
        const auto len = syms_[i + 1].rva - start;

        if (start < code_end) continue;

        bool ignore = false;
        for (const auto idx : syms_to_ignore)
        {
            if (idx == i)
            {
                ignore = true;
                break;
            }
        }
        if (ignore)
        {
            continue;
        }

        const auto cur = data.size();
        data.resize(cur + len);
        memcpy(data.data() + cur, code_orig.data() + start, len);

        syms_[i].rva = cur;
    }
    {
        const auto last = syms_.size() - 1;
        const auto start = syms_[last].rva;
        const auto len = code_orig.size_bytes() - start;

        bool ignore = false;
        for (const auto idx : syms_to_ignore)
        {
            if (idx == last)
            {
                ignore = true;
                break;
            }
        }
        if (!ignore)
        {
            auto cur = data.size();
            data.resize(cur + len);
            memcpy(data.data() + cur, code_orig.data() + start, len);
            syms_[last].rva = cur;
        }
    }

    std::print("Output encoded IR is {} bytes ({} KB, {} MB)\n", out.size(), out.size()>>10, out.size()>>20);
    std::print("Output encoded data is {} bytes ({} KB, {} MB)\n", data.size(), data.size()>>10, data.size()>>20);
    std::print("Original file is {} bytes\n", code_orig.size_bytes());
    {
        std::ofstream of("./out_ir.bin", std::ios_base::binary);
        of.write((const char*)out.data(), out.size());
        of.flush();
    }
    {
        std::ofstream of("./out_data.bin", std::ios_base::binary);
        of.write((const char*)data.data(), data.size());
        of.flush();
    }
}

//~

int
main()
{
    constexpr bool UER = true;
    constexpr bool FIX_N_DUMP = false;
    const char* path1111;
    if constexpr (UER)
    {
        path1111 = "../scp_cb_uer_1111";
    }
    else {
        // path1111 = "../scp_cb_ue_1111";
        path1111 = "../scp_cb_ue_my_1111";
    }
    auto known_sym_table = get_table();
    auto d = read_whole_file(path1111);
    const uint8_t* cur = d.data();

    // RWX page with both code and data (and constants)
    auto code_len = *(uint32_t*)cur;
    auto code = std::span<const uint8_t>(cur + 4, code_len);
    std::print("Code length: {} bytes ({} KB / {} MB)\n", code_len, code_len/1024, code_len/1024/1024);
    cur += 4 + code_len;

    //- Internal module's symbols
    auto syms_start = cur;
    auto syms_num = *(uint32_t*)cur;
    cur += 4;
    std::vector<Symbol> syms;
    syms.reserve(syms_num);
    for (size_t i = 0; i < syms_num; ++i)
    {
        Symbol sym;
        cur += read_symbol(cur, &sym);
        syms.emplace_back(sym);
    }
    std::print("Symbols num: {} (spans {} bytes)\n", syms_num, cur - syms_start);
    // Optional sort for my own pleasure!
#if 0
    std::sort(syms.begin(), syms.end(), [](const Symbol& a, const Symbol& b) -> int
        {
            return a.rva < b.rva;
        });
#endif
    // Print everything
#if 0
    size_t evil_match = 0;
    size_t evil_match_no = 0;
    for (size_t i = 0; i < syms.size(); ++i)
    {
        std::print(" - {} @{:08X}", syms[i].name, syms[i].rva);
        if (syms[i].name.length() > 2 && syms[i].name[0] == '_')
        {
            auto tc = syms[i].name[1];
            // array? || type || function || variable
            if (tc == 'a' || tc == 't' || tc == 'f' || tc == 'v')
            {
                const auto en = syms[i].name.substr(2);
                if constexpr (!UER)
                {
                    const auto eh = evil_hash(en);
                    const auto ehs = evil_hash_to_str(eh);
                    std::print(" | evil hash: {} {}", eh, ehs);

                    // std::print("\nm[{}] = \"{}\";\n", eh, en);
                }
                else {
                    // Try to find against known values...
                    uint32_t eh = evil_hash_str_back(en);
                    auto s = known_sym_table.find(eh);
                    if (s != known_sym_table.end())
                    {
                        std::print(" | evil match: {}", s->second);
                        evil_match++;
                    }
                    else {
                        std::print(" | {}", eh);
                        evil_match_no++;
                    }
                }
            }
        }
        std::print("\n");
    }
    std::print("Evil stats: yes/no - {}/{} out of total {}\n", evil_match, evil_match_no, evil_match + evil_match_no);
#endif

    //- Relative relocations.
    auto rel_relocs_start = cur;
    auto rel_relocs_num = *(uint32_t*)cur;
    cur += 4;
    std::vector<Relocation> rel_relocs;
    rel_relocs.reserve(rel_relocs_num);
    for (size_t i = 0; i < rel_relocs_num; ++i)
    {
        Symbol sym;
        cur += read_symbol(cur, &sym);
        rel_relocs.emplace_back((Relocation){ .symbol_name = sym.name, .rva = sym.rva });
    }
    std::print("Relative relocations num: {} (spans {} bytes)\n", rel_relocs.size(), cur - rel_relocs_start);
    // Optional sort for my own pleasure!
#if 0
    std::sort(rel_relocs.begin(), rel_relocs.end(), [](const Relocation& a, const Relocation& b) -> int
        {
            return a.rva < b.rva;
        });
#endif
    // Print everything
#if 0
    for (size_t i = 0; i < rel_relocs.size(); ++i)
    {
        std::string_view cls = "UNK32";
        if (rel_relocs[i].rva)
        {
            if (code[rel_relocs[i].rva - 1] == 0xE8)
            {
                cls = "E8  REL32";
            }
            else if (code[rel_relocs[i].rva - 1] == 0xE9) {
                cls = "E9  REL32";
            }
            else if (rel_relocs[i].rva >= 2)
            {
                /*
                    switch(t->op) {
                        case IR_SETEQ:func = negate ? "nz" : "z"; break;
                        case IR_SETNE:func = negate ? "z" : "nz"; break;
                        case IR_SETLT:func = negate ? "ge" : "l"; break;
                        case IR_SETGT:func = negate ? "le" : "g"; break;
                        case IR_SETLE:func = negate ? "g" : "le"; break;
                        case IR_SETGE:func = negate ? "l" : "ge"; break;
                        default:return 0;
                    }

                    so the only ones used are:
                    - jz jnz
                    - jge jl
                    - jle jg
                    - jl jge
                    jz jnz jg jge jl jle

                    FSGN uses JNA/JBE
                 */
                if (code[rel_relocs[i].rva - 2] == 0x0F)
                {
                    switch (code[rel_relocs[i].rva - 1])
                    {
                        // JA = JNBE (UNUSED?)
                        case 0x87: cls = "JA  REL32"; break;
                        // JAE = JNB = JNC
                        case 0x83: cls = "JAE REL32"; break;

                        // JB = JC = JNAE (UNUSED?)
                        case 0x82: cls = "JB  REL32"; break;
                        // JBE = JNA
                        case 0x86: cls = "JBE REL32"; break;

                        // JZ = JE
                        case 0x84: cls = "JZ  REL32"; break;

                        case 0x8F: cls = "JG  REL32"; break;
                        case 0x8D: cls = "JGE REL32"; break;

                        case 0x8C: cls = "JL  REL32"; break;
                        // JLE = JNG
                        case 0x8E: cls = "JLE REL32"; break;

                        case 0x85: cls = "JNE REL32"; break;

                        default: cls = "JCUNK REL32"; break;
                    }
                }
            }
        }

        std::print(" - {} @{:08X} (rel32) | {}", rel_relocs[i].symbol_name, rel_relocs[i].rva, cls);

        if (rel_relocs[i].symbol_name.length() > 2 && rel_relocs[i].symbol_name[0] == '_')
        {
            auto tc = rel_relocs[i].symbol_name[1];
            // array? || type || function || variable
            if (tc == 'a' || tc == 't' || tc == 'f' || tc == 'v')
            {
                const auto en = rel_relocs[i].symbol_name.substr(2);
                if constexpr (!UER)
                {
                    const auto eh = evil_hash(en);
                    const auto ehs = evil_hash_to_str(eh);
                    std::print(" | evil hash: {} {}", eh, ehs);

                    std::print("\nm[{}] = \"{}\";\n", eh, en);
                }
                else {
                    // Try to find against known values...
                    uint32_t eh = evil_hash_str_back(en);
                    auto s = known_sym_table.find(eh);
                    if (s != known_sym_table.end())
                    {
                        std::print(" | evil match: {}", s->second);
                        evil_match++;
                    }
                    else {
                        std::print(" | {}", eh);
                        evil_match_no++;
                    }
                }
            }
        }

        std::print("\n");
    }
#endif

    //- Absolute relocations
    auto abs_relocs_start = cur;
    auto abs_relocs_num = *(uint32_t*)cur;
    cur += 4;
    std::vector<Relocation> abs_relocs;
    abs_relocs.reserve(abs_relocs_num);
    for (size_t i = 0; i < abs_relocs_num; ++i)
    {
        Symbol sym;
        cur += read_symbol(cur, &sym);
        abs_relocs.emplace_back((Relocation){ .symbol_name = sym.name, .rva = sym.rva });
    }
    std::print("Absolute relocations num: {} (spans {} bytes)\n", abs_relocs.size(), cur - abs_relocs_start);
    // Optional sort for my own pleasure!
#if 0
    std::sort(abs_relocs.begin(), abs_relocs.end(), [](const Relocation& a, const Relocation& b) -> int
        {
            return a.rva < b.rva;
        });
#endif
    // Print everything
#if 0
    for (size_t i = 0; i < abs_relocs.size(); ++i)
    {
        std::string_view cls = "UNK";
        if (abs_relocs[i].rva)
        {
            if (code[abs_relocs[i].rva - 1] == 0xB8)
            {
                cls = "MOV EAX, ABS";
            }
            else if (code[abs_relocs[i].rva - 1] == 0xBE)
            {
                cls = "MOV ESI, ABS";
            }
            else if (code[abs_relocs[i].rva - 1] == 0xBB)
            {
                cls = "MOV EBX, ABS";
            }
            else if (abs_relocs[i].rva >= 2 && code[abs_relocs[i].rva - 2] == 0x89 && code[abs_relocs[i].rva - 1] == 0x05)
            {
                cls = "MOV [ABS], EAX";
            }
            else if (abs_relocs[i].rva >= 2 && code[abs_relocs[i].rva - 2] == 0xC7 && code[abs_relocs[i].rva - 1] == 0x05)
            {
                cls = "MOV [dword ptr [ABS]], EAX";
            }
            else if (abs_relocs[i].rva >= 3 && code[abs_relocs[i].rva - 3] == 0xC7 && code[abs_relocs[i].rva - 2] == 0x04 && code[abs_relocs[i].rva - 1] == 0x24)
            {
                cls = "MOV [ESP], ABS";
            }
        }
        std::print(" - {} @{:08X} (abs) | {}", abs_relocs[i].symbol_name, abs_relocs[i].rva, cls);

        if (abs_relocs[i].symbol_name.length() > 2 && abs_relocs[i].symbol_name[0] == '_')
        {
            auto tc = abs_relocs[i].symbol_name[1];
            // array? || type || function || variable
            if (tc == 'a' || tc == 't' || tc == 'f' || tc == 'v')
            {
                const auto en = abs_relocs[i].symbol_name.substr(2);
                if constexpr (!UER)
                {
                    const auto eh = evil_hash(en);
                    const auto ehs = evil_hash_to_str(eh);
                    std::print(" | evil hash: {} {}", eh, ehs);

                    std::print("\nm[{}] = \"{}\";\n", eh, en);
                }
                else {
                    // Try to find against known values...
                    uint32_t eh = evil_hash_str_back(en);
                    auto s = known_sym_table.find(eh);
                    if (s != known_sym_table.end())
                    {
                        std::print(" | evil match: {}", s->second);
                        evil_match++;
                    }
                    else {
                        std::print(" | {}", eh);
                        evil_match_no++;
                    }
                }
            }
        }

        std::print("\n");
    }
#endif

    decompiler(code, syms, rel_relocs, abs_relocs);

    if constexpr (FIX_N_DUMP) {
        uint8_t* code_ptr = (uint8_t*)code.data();

        // For ghetto fix to zero.
        d[0] = 0xC3;
        d[1] = 0xCC;
        d[2] = 0xCC;
        d[3] = 0xCC;

        // First let's fix relatives
        for (const auto &rel : rel_relocs)
        {
            auto sym = syms.begin();
            for (; sym < syms.end(); sym++)
            {
                if (sym->name == rel.symbol_name)
                {
                    break;
                }
            }
            if (sym == syms.end())
            {
                // std::print("Fix fail for rel32: {} @{:08X}\n", rel.symbol_name, rel.rva);

                // Gheto fix to zero.
                auto rp = (int32_t*)(code_ptr + rel.rva);
                rp[0] += -4 - (int32_t)rel.rva;

                continue;
            }

            auto rp = (int32_t*)(code_ptr + rel.rva);
            rp[0] += (int32_t)sym->rva - (int32_t)rel.rva;
        }

        // Now absolutes
        for (const auto &rel : abs_relocs)
        {
            auto sym = syms.begin();
            for (; sym < syms.end(); sym++)
            {
                if (sym->name == rel.symbol_name)
                {
                    break;
                }
            }
            if (sym == syms.end())
            {
                std::print("Fix fail for abs: {} @{:08X}\n", rel.symbol_name, rel.rva);
                continue;
            }

            auto rp = (int32_t*)(code_ptr + rel.rva);
            rp[0] += sym->rva + 4;
        }

        std::ofstream of("1111_fix.bin", std::ios_base::binary | std::ios_base::out);
        of.write((const char*)d.data(), d.size());
        of.flush();
        of.close();
    }

    return 0;
}
