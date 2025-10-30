"use client";

import { useState } from "react";
import {
  Table,
  TableBody,
  TableCaption,
  TableCell,
  TableFooter,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

const AppResultsSection = () => {
  //  later this data will be from the ml model
  const table_data = [
    {
      team: "Los Angeles Clippers",
      rank: 1,
      championship_prob: 84.31,
    },
    {
      team: "Los Angeles Lakers",
      rank: 1,
      championship_prob: 84.31,
    },
    {
      team: "Denver Nuggets",
      rank: 3,
      championship_prob: 82.43,
    },
    {
      team: "Cleveland Cavaliers",
      rank: 4,
      championship_prob: 79.4,
    },
    {
      team: "Golden State Warriors",
      rank: 5,
      championship_prob: 70.55,
    },
  ];

  interface Team {
    team: string;
    rank: number;
    championship_prob: number;
  }

  const [selectedTeam, setSelectedTeam] = useState<Team | null>(null);

  return (
    <div className="p-5 w-full max-w-4xl mx-auto">
      <Table>
        <TableCaption>Top 5 Predicted Teams</TableCaption>
        <TableHeader>
          <TableRow>
            {/* <TableHead className="w-[100px]">Top 5 Predicted Teams</TableHead> */}
            <TableHead>Team</TableHead>
            <TableHead>Rank</TableHead>
            <TableHead>Prob</TableHead>
          </TableRow>
        </TableHeader>
        {/* table body content */}
        <TableBody>
          {table_data.map((tdata) => (
            <TableRow
              key={tdata.team}
              onClick={() => setSelectedTeam(tdata)}
              className="cursor-pointer hover:bg-muted/50"
            >
              <TableCell className="font-medium">{tdata.team}</TableCell>
              <TableCell>{tdata.rank}</TableCell>
              <TableCell>{tdata.championship_prob}%</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
};

export default AppResultsSection;
