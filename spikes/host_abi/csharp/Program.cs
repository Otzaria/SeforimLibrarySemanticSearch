// The same binding style Kitvei HaKodesh uses for its native libraries ([LibraryImport], AOT-safe).
using System;
using System.Runtime.InteropServices;
using System.Text;

static unsafe partial class Native
{
    const string Lib = "seforim_semantic";
    [LibraryImport(Lib)] internal static partial uint slss_abi_version();
    [LibraryImport(Lib)] internal static partial nint slss_last_error();
    [LibraryImport(Lib)] internal static partial nint slss_open(byte* db, nuint len);
    [LibraryImport(Lib)] internal static partial void slss_close(nint lib);
    [LibraryImport(Lib)] internal static partial byte* slss_search(nint lib, byte* q, nuint len, uint k, out nuint outLen);
    [LibraryImport(Lib)] internal static partial void slss_free(byte* p, nuint len);
}

static unsafe class Program
{
    static int Main(string[] args)
    {
        Console.WriteLine($"abi={Native.slss_abi_version()}");
        byte[] db = Encoding.UTF8.GetBytes(args[0]);
        nint lib;
        fixed (byte* p = db) lib = Native.slss_open(p, (nuint)db.Length);
        if (lib == 0) { Console.WriteLine(Marshal.PtrToStringUTF8(Native.slss_last_error())); return 1; }
        byte[] q = Encoding.UTF8.GetBytes(args[1]);
        byte* res; nuint n;
        fixed (byte* p = q) res = Native.slss_search(lib, p, (nuint)q.Length, 3, out n);
        Console.WriteLine("csharp hits " + Encoding.UTF8.GetString(res, (int)n));
        Native.slss_free(res, n);
        Native.slss_close(lib);
        return 0;
    }
}
