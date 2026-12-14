#!/usr/bin/perl
# Workaround for GCC < 12.3 ICE (PR c++/103081): class-scope "using enum type;" crashes tsubst_copy in templates.
# Replaces each "using enum type;" in src/global/enums.h with explicit static constexpr aliases of the enumerators.

###! USAGE:
###! cd /home/dp336/dp336/shared/entity        # Go to the etity directory
###! perl entity_Tursa.pl src/global/enums.h   # expect: replaced 7 ... 0 remaining


use strict;
use warnings;

my $header_path = $ARGV[0] // "src/global/enums.h";
open(my $input_handle, '<', $header_path) or die "cannot read $header_path: $!";
my $header_text = do { local $/; <$input_handle> };
close($input_handle);

# build "static constexpr type NAME = type::NAME;" for every enumerator in the enum body
sub build_aliases {
  my ($enum_definition, $enum_body, $indent) = @_;
  my @enumerator_names;
  for my $entry (split(/,/, $enum_body)) {
    $entry =~ s{//.*}{};            # strip line comments
    $entry =~ s/^\s+|\s+$//g;       # trim whitespace
    next if $entry eq '';
    my ($name) = split(/=/, $entry);
    $name =~ s/\s+$//;
    push(@enumerator_names, $name);
  }
  my @alias_lines = map { "static constexpr type $_ = type::$_;" } @enumerator_names;
  return $enum_definition . $indent . join($indent, @alias_lines);
}

# match: enum class type [: base] { ... }; <whitespace> using enum type;
my $number_of_replacements = ($header_text =~ s{(enum\s+class\s+type\b[^{]*\{([^}]*)\};)(\s*)using\s+enum\s+type\s*;}{build_aliases($1, $2, $3)}ge);
$number_of_replacements ||= 0;
my $remaining_using_enum = () = $header_text =~ /using\s+enum/g;
print "replaced $number_of_replacements 'using enum type;' blocks, $remaining_using_enum remaining\n";

open(my $output_handle, '>', $header_path) or die "cannot write $header_path: $!";
print $output_handle $header_text;
close($output_handle);
